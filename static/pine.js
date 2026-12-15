/*
 * Mini Pine Script (v5 subset) interpreter for the Aasiom chart.
 * Runs bar-by-bar like TradingView: series history (x[1]), var, :=, if/else blocks,
 * tuples, inputs, ta.* indicators, plot / hline / plotshape / barcolor.
 * Not supported: user functions, arrays/matrices, request.*, strategy.*, drawings (line/label/box).
 */
(function (global) {
  "use strict";
  const isNa = v => v === undefined || v === null || (typeof v === "number" && isNaN(v));
  const truthy = v => !isNa(v) && v !== false && v !== 0;
  const err = (line, msg) => { const e = new Error(`Line ${line}: ${msg}`); e.pine = true; return e; };

  /* ------------------------------------------------------------------ lexer */
  const TOKEN = /\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?)|([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)|(:=|==|!=|<=|>=|=>|\+=|-=|\*=|\/=|[-+*\/%<>=?:,()\[\]]))/y;
  function stripComment(s) {
    let q = null;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (q) { if (c === "\\") i++; else if (c === q) q = null; }
      else if (c === '"' || c === "'") q = c;
      else if (c === "/" && s[i + 1] === "/") return s.slice(0, i);
    }
    return s;
  }
  function lex(s, ln) {
    const out = []; TOKEN.lastIndex = 0; let m;
    while (TOKEN.lastIndex < s.length) {
      const at = TOKEN.lastIndex;
      if (!s.slice(at).trim()) break;
      m = TOKEN.exec(s);
      if (!m) throw err(ln, `Unexpected character "${s.slice(at).trim()[0]}"`);
      if (m[1] !== undefined) out.push({ t: "num", v: parseFloat(m[1]), ln });
      else if (m[2] !== undefined) out.push({ t: "str", v: m[2].slice(1, -1).replace(/\\(.)/g, "$1"), ln });
      else if (m[3] !== undefined) out.push({ t: "col", v: m[3], ln });
      else if (m[4] !== undefined) out.push({ t: "id", v: m[4], ln });
      else out.push({ t: "op", v: m[5], ln });
    }
    return out;
  }
  const CONT_OPS = new Set(["+", "-", "*", "/", "%", "?", ":", ",", "=", ":=", "==", "!=", "<", ">", "<=", ">=", "(", "["]);
  function logicalLines(src) {
    const out = []; let cur = null, depth = 0;
    src.replace(/\r/g, "").split("\n").forEach((raw, idx) => {
      const text = stripComment(raw);
      if (!text.trim()) return;
      const toks = lex(text, idx + 1);
      const last = cur && cur.toks[cur.toks.length - 1];
      const joins = cur && (depth > 0 || (last && ((last.t === "op" && CONT_OPS.has(last.v)) || (last.t === "id" && (last.v === "and" || last.v === "or")))));
      if (joins) cur.toks.push(...toks);
      else { cur = { indent: text.match(/^[ \t]*/)[0].replace(/\t/g, "    ").length, toks: toks.slice(), line: idx + 1 }; out.push(cur); }
      depth = 0;
      for (const t of cur.toks) if (t.t === "op") { if (t.v === "(" || t.v === "[") depth++; else if (t.v === ")" || t.v === "]") depth--; }
    });
    return out;
  }

  /* ------------------------------------------------------------------ parser */
  let NID = 0;
  const PREC = { or: 1, and: 2, "==": 3, "!=": 3, "<": 4, ">": 4, "<=": 4, ">=": 4, "+": 5, "-": 5, "*": 6, "/": 6, "%": 6 };
  const TYPES = new Set(["int", "float", "bool", "color", "string", "series", "simple", "const", "line", "label"]);
  class TP {
    constructor(toks, line) { this.t = toks; this.i = 0; this.line = line; }
    peek(o = 0) { return this.t[this.i + o]; }
    next() { return this.t[this.i++]; }
    isOp(v, o = 0) { const t = this.peek(o); return t && t.t === "op" && t.v === v; }
    isId(v, o = 0) { const t = this.peek(o); return t && t.t === "id" && t.v === v; }
    expect(v) { const t = this.next(); if (!t || t.v !== v) throw err(this.line, `Expected "${v}"${t ? ` but found "${t.v}"` : ""}`); return t; }
    done() { return this.i >= this.t.length; }
    end() { if (!this.done()) throw err(this.line, `Unexpected "${this.peek().v}"`); }
    expr() { return this.ternary(); }
    ternary() {
      const c = this.bin(1);
      if (this.isOp("?")) { this.next(); const a = this.ternary(); this.expect(":"); const b = this.ternary(); return { k: "tern", c, a, b }; }
      return c;
    }
    binop() { const t = this.peek(); if (!t) return null; if (t.t === "op" && PREC[t.v]) return t.v; if (t.t === "id" && (t.v === "and" || t.v === "or")) return t.v; return null; }
    bin(min) {
      let left = this.unary();
      for (let op = this.binop(); op && PREC[op] >= min; op = this.binop()) {
        this.next(); const right = this.bin(PREC[op] + 1); left = { k: "bin", op, l: left, r: right };
      }
      return left;
    }
    unary() {
      if (this.isOp("-") || this.isOp("+")) { const op = this.next().v; return { k: "un", op, e: this.unary() }; }
      if (this.isId("not")) { this.next(); return { k: "un", op: "not", e: this.unary() }; }
      return this.postfix(this.primary());
    }
    postfix(e) {
      while (this.isOp("[")) { this.next(); const n = this.expr(); this.expect("]"); e = { k: "hist", e, n, id: ++NID }; }
      return e;
    }
    primary() {
      const t = this.next();
      if (!t) throw err(this.line, "Unexpected end of line");
      if (t.t === "num") return { k: "num", v: t.v };
      if (t.t === "str") return { k: "str", v: t.v };
      if (t.t === "col") return { k: "col", v: t.v };
      if (t.t === "op" && t.v === "(") { const e = this.expr(); this.expect(")"); return e; }
      if (t.t === "id") {
        if (t.v === "true") return { k: "num", v: true };
        if (t.v === "false") return { k: "num", v: false };
        if (this.isOp("(")) {
          this.next(); const args = [], named = {};
          while (!this.isOp(")")) {
            const a = this.peek(), b = this.peek(1);
            if (a && a.t === "id" && b && b.t === "op" && b.v === "=") { this.next(); this.next(); named[a.v] = this.expr(); }
            else args.push(this.expr());
            if (this.isOp(",")) this.next(); else break;
          }
          this.expect(")");
          return { k: "call", fn: t.v, args, named, id: ++NID, line: this.line };
        }
        return { k: "var", name: t.v, line: this.line };
      }
      throw err(this.line, `Unexpected "${t.v}"`);
    }
  }
  function parse(src) {
    const L = logicalLines(src); let li = 0;
    function block(indent) {
      const out = [];
      while (li < L.length && L[li].indent >= indent) {
        if (L[li].indent > indent) throw err(L[li].line, "Unexpected indentation");
        out.push(statement());
      }
      return out;
    }
    function body(parent) {
      if (li >= L.length || L[li].indent <= parent.indent) throw err(parent.line, "Expected an indented block");
      return block(L[li].indent);
    }
    function statement() {
      const ln = L[li++], p = new TP(ln.toks, ln.line);
      if (p.isId("if")) {
        p.next(); const cond = p.expr(); p.end();
        const node = { k: "if", cond, body: body(ln), els: null, line: ln.line };
        let tail = node;
        while (li < L.length && L[li].indent === ln.indent && L[li].toks[0] && L[li].toks[0].t === "id" && L[li].toks[0].v === "else") {
          const e = L[li++], q = new TP(e.toks, e.line); q.next();
          if (q.isId("if")) { q.next(); const c = q.expr(); q.end(); const n = { k: "if", cond: c, body: body(e), els: null, line: e.line }; tail.els = [n]; tail = n; }
          else { q.end(); tail.els = body(e); break; }
        }
        return node;
      }
      if (p.isOp("[")) {                                  // [a, b] = f(...)
        const save = p.i; p.next(); const names = [];
        while (p.peek() && p.peek().t === "id") { names.push(p.next().v); if (p.isOp(",")) p.next(); else break; }
        if (p.isOp("]") && p.isOp("=", 1)) { p.next(); p.next(); const e = p.expr(); p.end(); return { k: "tuple", names, e, line: ln.line }; }
        p.i = save;
      }
      let isVar = false;
      if (p.isId("var") || p.isId("varip")) { p.next(); isVar = true; }
      while (p.peek() && p.peek().t === "id" && TYPES.has(p.peek().v) && p.peek(1) && p.peek(1).t === "id") p.next();
      const a = p.peek(), b = p.peek(1);
      if (a && a.t === "id" && b && b.t === "op") {
        if (b.v === "(" ) {
          // function definition f(x) => ...
          let j = 2, depth = 1; while (p.peek(j) && depth) { if (p.isOp("(", j)) depth++; if (p.isOp(")", j)) depth--; j++; }
          if (p.isOp("=>", j)) throw err(ln.line, "User-defined functions are not supported yet");
        }
        if (b.v === "=" || b.v === ":=" || b.v === "+=" || b.v === "-=" || b.v === "*=" || b.v === "/=") {
          p.next(); p.next(); const e = p.expr(); p.end();
          return { k: b.v === "=" ? "decl" : "assign", op: b.v, name: a.v, e, isVar, line: ln.line };
        }
      }
      if (isVar) throw err(ln.line, "Expected a variable declaration after 'var'");
      const e = p.expr(); p.end();
      return { k: "expr", e, line: ln.line };
    }
    return block(L.length ? L[0].indent : 0);
  }

  /* ------------------------------------------------------------------ constants */
  const COLORS = { red: "#F23645", green: "#089981", blue: "#2962FF", orange: "#FF9800", purple: "#9C27B0", yellow: "#FFEB3B",
    white: "#FFFFFF", black: "#000000", gray: "#787B86", silver: "#B2B5BE", teal: "#00897B", aqua: "#00BCD4", lime: "#00E676",
    maroon: "#880E4F", navy: "#311B92", fuchsia: "#E040FB", olive: "#808000" };
  const CONST = {
    "plot.style_line": "line", "plot.style_linebr": "line", "plot.style_stepline": "step", "plot.style_steplinebr": "step",
    "plot.style_histogram": "hist", "plot.style_columns": "hist", "plot.style_area": "line", "plot.style_areabr": "line",
    "plot.style_circles": "circles", "plot.style_cross": "circles",
    "location.abovebar": "aboveBar", "location.belowbar": "belowBar", "location.top": "aboveBar", "location.bottom": "belowBar", "location.absolute": "inBar",
    "shape.triangleup": "arrowUp", "shape.arrowup": "arrowUp", "shape.labelup": "arrowUp", "shape.triangledown": "arrowDown",
    "shape.arrowdown": "arrowDown", "shape.labeldown": "arrowDown", "shape.circle": "circle", "shape.square": "square",
    "shape.diamond": "square", "shape.cross": "circle", "shape.xcross": "circle", "shape.flag": "square",
    "hline.style_solid": 0, "hline.style_dotted": 1, "hline.style_dashed": 2, "line.style_solid": 0, "line.style_dotted": 1, "line.style_dashed": 2,
    "size.tiny": 0, "size.small": 1, "size.normal": 1, "size.large": 2, "size.huge": 3, "size.auto": 1,
    "math.pi": Math.PI, "math.e": Math.E, "barstate.isconfirmed": true,
  };
  for (const c in COLORS) CONST["color." + c] = COLORS[c];
  function withAlpha(c, transp) {
    if (isNa(c)) return c;
    const a = Math.max(0, Math.min(1, 1 - (+transp || 0) / 100));
    let r, g, b;
    if (/^#[0-9a-f]{6}/i.test(c)) { r = parseInt(c.slice(1, 3), 16); g = parseInt(c.slice(3, 5), 16); b = parseInt(c.slice(5, 7), 16); }
    else { const m = String(c).match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/); if (!m) return c; [r, g, b] = [m[1], m[2], m[3]]; }
    return `rgba(${r},${g},${b},${a})`;
  }
  function hexColor(c) { return c.length === 9 ? withAlpha(c.slice(0, 7), 100 - parseInt(c.slice(7), 16) / 2.55) : c; }

  /* ------------------------------------------------------------------ indicator maths */
  function emaStep(o, x, len, alpha) {
    if (isNa(x)) return o.v === undefined ? NaN : o.v;
    if (o.v === undefined) { o.n = (o.n || 0) + 1; o.sum = (o.sum || 0) + x; if (o.n < len) return NaN; o.v = o.sum / len; return o.v; }
    return (o.v = alpha * x + (1 - alpha) * o.v);
  }
  const ema = (o, x, len) => emaStep(o, x, len, 2 / (len + 1));
  const rma = (o, x, len) => emaStep(o, x, len, 1 / len);
  function win(o, x, len) { (o.b || (o.b = [])).push(x); if (o.b.length > len) o.b.shift(); return o.b.length < len ? null : o.b; }
  function smaW(b) { let s = 0; for (const v of b) { if (isNa(v)) return NaN; s += v; } return s / b.length; }
  const sub = (s, k) => s[k] || (s[k] = {});

  /* ------------------------------------------------------------------ interpreter */
  function compile(src) {
    NID = 0;
    const ast = parse(src);
    const meta = { title: "Script", overlay: false };
    const ind = ast.find(s => s.k === "expr" && s.e.k === "call" && /^(indicator|study|strategy)$/.test(s.e.fn));
    if (ind) {
      const c = ind.e, t = c.args[0] || c.named.title, ov = c.named.overlay || c.args[2];
      if (t && t.k === "str") meta.title = t.v;
      if (c.named.shorttitle && c.named.shorttitle.k === "str") meta.short = c.named.shorttitle.v;
      if (ov && ov.k === "num") meta.overlay = ov.v === true;
    }
    return { ast, meta };
  }

  function run(prog, bars, opts = {}) {
    const N = bars.length, tz = opts.tzShift || 0;
    const vars = Object.create(null), varNames = new Set(), st = Object.create(null);
    const plots = {}, hlines = {}, shapes = [], barcolors = [];
    let i = 0;

    const series = (name, j) => {
      const b = bars[j]; if (!b) return NaN;
      switch (name) {
        case "open": return b.open; case "high": return b.high; case "low": return b.low; case "close": return b.close;
        case "volume": return b.volume || 0; case "hl2": return (b.high + b.low) / 2; case "hlc3": return (b.high + b.low + b.close) / 3;
        case "ohlc4": return (b.open + b.high + b.low + b.close) / 4; case "hlcc4": return (b.high + b.low + 2 * b.close) / 4;
        case "time": case "time_close": return (b.time - tz) * 1000; case "bar_index": return j; case "last_bar_index": return N - 1;
        case "ta.tr": { const p = bars[j - 1]; return p ? Math.max(b.high - b.low, Math.abs(b.high - p.close), Math.abs(b.low - p.close)) : b.high - b.low; }
        case "dayofweek": return new Date(b.time * 1000).getUTCDay() + 1;
        case "hour": return new Date(b.time * 1000).getUTCHours(); case "minute": return new Date(b.time * 1000).getUTCMinutes();
      }
      return undefined;
    };
    function readVar(name, j, line) {
      if (name in vars) { const v = vars[name][j]; return v === undefined ? NaN : v; }
      if (name === "na") return NaN;
      const s = series(name, j); if (s !== undefined) return s;
      if (name in CONST) return CONST[name];
      if (name === "barstate.islast") return j === N - 1;
      if (name === "barstate.isfirst") return j === 0;
      throw err(line, `Undeclared identifier "${name}"`);
    }
    function ev(n) {
      switch (n.k) {
        case "num": case "str": return n.v;
        case "col": return hexColor(n.v);
        case "var": return readVar(n.name, i, n.line);
        case "un": { const v = ev(n.e); return n.op === "-" ? -v : n.op === "not" ? !truthy(v) : +v; }
        case "bin": {
          if (n.op === "and") return truthy(ev(n.l)) && truthy(ev(n.r));
          if (n.op === "or") return truthy(ev(n.l)) || truthy(ev(n.r));
          const a = ev(n.l), b = ev(n.r);
          switch (n.op) {
            case "+": return typeof a === "string" || typeof b === "string" ? String(a) + String(b) : a + b;
            case "-": return a - b; case "*": return a * b; case "/": return a / b; case "%": return a % b;
            case "==": return !isNa(a) && !isNa(b) && a === b; case "!=": return !isNa(a) && !isNa(b) && a !== b;
            case "<": return a < b; case ">": return a > b; case "<=": return a <= b; case ">=": return a >= b;
          }
          return NaN;
        }
        case "tern": return truthy(ev(n.c)) ? ev(n.a) : ev(n.b);
        case "hist": {
          const k = Math.round(ev(n.n)); if (!(k >= 0)) return NaN;
          if (n.e.k === "var") return i - k < 0 ? NaN : readVar(n.e.name, i - k, n.e.line);
          const h = st["h" + n.id] || (st["h" + n.id] = []);
          h[i] = ev(n.e);
          return i - k < 0 || h[i - k] === undefined ? NaN : h[i - k];
        }
        case "call": return call(n);
      }
      throw err(n.line || "?", "Bad expression");
    }
    function A(n, idx, name, def) {
      const e = n.named[name] || n.args[idx];
      return e === undefined ? def : ev(e);
    }
    function call(n) {
      let f = n.fn;
      if (!f.includes(".") && TA[f]) f = "ta." + f;                  // v4 names: sma(), rsi()...
      if (/^(abs|max|min|sqrt|log|exp|pow|round|floor|ceil|sign|avg)$/.test(f)) f = "math." + f;
      if (f.startsWith("ta.") && TA[f.slice(3)]) return TA[f.slice(3)](sub(st, "t" + n.id), n);
      switch (f) {
        case "indicator": case "study": case "strategy": return NaN;
        case "input": case "input.int": case "input.float": case "input.bool": case "input.source": case "input.string":
        case "input.color": case "input.timeframe": case "input.symbol": case "input.price": case "input.session":
          return A(n, 0, "defval", NaN);
        case "nz": { const v = A(n, 0, "source"); return isNa(v) ? A(n, 1, "replacement", 0) : v; }
        case "na": return isNa(A(n, 0, "x"));
        case "fixnan": { const v = A(n, 0, "source"), o = sub(st, "f" + n.id); if (!isNa(v)) o.v = v; return o.v === undefined ? NaN : o.v; }
        case "math.abs": return Math.abs(A(n, 0, "number"));
        case "math.max": return Math.max(...n.args.map(ev));
        case "math.min": return Math.min(...n.args.map(ev));
        case "math.avg": { const xs = n.args.map(ev); return xs.reduce((a, b) => a + b, 0) / xs.length; }
        case "math.sqrt": return Math.sqrt(A(n, 0, "number")); case "math.log": return Math.log(A(n, 0, "number"));
        case "math.exp": return Math.exp(A(n, 0, "number")); case "math.pow": return Math.pow(A(n, 0, "base"), A(n, 1, "exponent"));
        case "math.floor": return Math.floor(A(n, 0, "number")); case "math.ceil": return Math.ceil(A(n, 0, "number"));
        case "math.sign": return Math.sign(A(n, 0, "number"));
        case "math.round": { const v = A(n, 0, "number"), p = A(n, 1, "precision", 0); const m = Math.pow(10, p); return Math.round(v * m) / m; }
        case "color.new": return withAlpha(A(n, 0, "color"), A(n, 1, "transp", 0));
        case "color.rgb": return `rgba(${A(n, 0, "red")},${A(n, 1, "green")},${A(n, 2, "blue")},${1 - A(n, 3, "transp", 0) / 100})`;
        case "str.tostring": return String(A(n, 0, "value"));
        case "plot": {
          const p = plots[n.id] || (plots[n.id] = { title: A(n, 1, "title", "Plot " + (Object.keys(plots).length + 1)), lw: A(n, 3, "linewidth", 1), style: A(n, 4, "style", "line"), values: new Array(N), colors: new Array(N) });
          const v = A(n, 0, "series"); p.values[i] = typeof v === "boolean" ? +v : v; p.colors[i] = A(n, 2, "color", undefined);
          return NaN;
        }
        case "hline": if (!hlines[n.id]) hlines[n.id] = { price: A(n, 0, "price"), title: A(n, 1, "title", ""), color: A(n, 2, "color", "#787B86"), style: A(n, 3, "linestyle", 2) }; return NaN;
        case "plotshape": case "plotchar": case "plotarrow": {
          const v = A(n, 0, "series");
          if (truthy(v)) shapes.push({ i, title: A(n, 1, "title", ""), shape: f === "plotchar" ? "circle" : A(n, 2, "style", "circle"),
            pos: A(n, 3, "location", "aboveBar"), color: A(n, 4, "color", "#2962FF"), text: A(n, 6, "text", f === "plotchar" ? A(n, 2, "char", "") : "") });
          return NaN;
        }
        case "barcolor": barcolors[i] = A(n, 0, "color"); return NaN;
        case "bgcolor": case "fill": case "alertcondition": case "alert": case "label.new": case "line.new": case "box.new":
        case "strategy.entry": case "strategy.close": case "strategy.exit": case "runtime.error": return NaN;
      }
      throw err(n.line, `Function "${n.fn}" is not supported`);
    }

    /* ta.* : one state object per call site, stepped once per bar (TradingView semantics) */
    const TA = {
      sma: (s, n) => { const b = win(s, A(n, 0, "source"), A(n, 1, "length")); return b ? smaW(b) : NaN; },
      ema: (s, n) => ema(s, A(n, 0, "source"), A(n, 1, "length")),
      rma: (s, n) => rma(s, A(n, 0, "source"), A(n, 1, "length")),
      wma: (s, n) => { const len = A(n, 1, "length"), b = win(s, A(n, 0, "source"), len); if (!b) return NaN; let num = 0, den = 0; b.forEach((v, j) => { num += v * (j + 1); den += j + 1; }); return num / den; },
      vwma: (s, n) => { const len = A(n, 1, "length"), x = A(n, 0, "source"), v = series("volume", i); const a = win(sub(s, "a"), x * v, len), b = win(sub(s, "b"), v, len); return a && b ? smaW(a) / smaW(b) : NaN; },
      hma: (s, n) => { const len = A(n, 1, "length"), x = A(n, 0, "source"); const w = (o, v, l) => { const b = win(o, v, l); if (!b) return NaN; let nm = 0, d = 0; b.forEach((q, j) => { nm += q * (j + 1); d += j + 1; }); return nm / d; };
        return w(sub(s, "c"), 2 * w(sub(s, "a"), x, Math.floor(len / 2)) - w(sub(s, "b"), x, len), Math.floor(Math.sqrt(len))); },
      rsi: (s, n) => { const x = A(n, 0, "source"), len = A(n, 1, "length"); const p = s.p; s.p = x; if (p === undefined) return NaN; const ch = x - p;
        const up = rma(sub(s, "u"), Math.max(ch, 0), len), dn = rma(sub(s, "d"), Math.max(-ch, 0), len);
        return isNa(up) || isNa(dn) ? NaN : dn === 0 ? 100 : up === 0 ? 0 : 100 - 100 / (1 + up / dn); },
      stdev: (s, n) => { const b = win(s, A(n, 0, "source"), A(n, 1, "length")); if (!b) return NaN; const m = smaW(b); return Math.sqrt(b.reduce((a, v) => a + (v - m) ** 2, 0) / b.length); },
      highest: (s, n) => { const two = n.args.length + Object.keys(n.named).length >= 2; const x = two ? A(n, 0, "source") : series("high", i), len = two ? A(n, 1, "length") : A(n, 0, "length"); const b = win(s, x, len); return b ? Math.max(...b) : NaN; },
      lowest: (s, n) => { const two = n.args.length + Object.keys(n.named).length >= 2; const x = two ? A(n, 0, "source") : series("low", i), len = two ? A(n, 1, "length") : A(n, 0, "length"); const b = win(s, x, len); return b ? Math.min(...b) : NaN; },
      change: (s, n) => { const x = A(n, 0, "source"), len = A(n, 1, "length", 1); const b = win(s, x, len + 1); return b ? x - b[0] : NaN; },
      mom: (s, n) => { const x = A(n, 0, "source"), len = A(n, 1, "length"); const b = win(s, x, len + 1); return b ? x - b[0] : NaN; },
      roc: (s, n) => { const x = A(n, 0, "source"), len = A(n, 1, "length"); const b = win(s, x, len + 1); return b ? 100 * (x - b[0]) / b[0] : NaN; },
      cum: (s, n) => (s.v = (s.v || 0) + (A(n, 0, "source") || 0)),
      tr: () => series("ta.tr", i),
      atr: (s, n) => rma(s, series("ta.tr", i), A(n, 0, "length")),
      cci: (s, n) => { const x = A(n, 0, "source"), b = win(s, x, A(n, 1, "length")); if (!b) return NaN; const m = smaW(b); const md = b.reduce((a, v) => a + Math.abs(v - m), 0) / b.length; return md ? (x - m) / (0.015 * md) : 0; },
      stoch: (s, n) => { const x = A(n, 0, "source"), len = A(n, 3, "length"); const h = win(sub(s, "h"), A(n, 1, "high"), len), l = win(sub(s, "l"), A(n, 2, "low"), len); if (!h || !l) return NaN; const hh = Math.max(...h), ll = Math.min(...l); return hh === ll ? 0 : 100 * (x - ll) / (hh - ll); },
      crossover: (s, n) => { const a = A(n, 0, "source1"), b = A(n, 1, "source2"); const r = s.a !== undefined && a > b && s.a <= s.b; s.a = a; s.b = b; return r; },
      crossunder: (s, n) => { const a = A(n, 0, "source1"), b = A(n, 1, "source2"); const r = s.a !== undefined && a < b && s.a >= s.b; s.a = a; s.b = b; return r; },
      cross: (s, n) => { const a = A(n, 0, "source1"), b = A(n, 1, "source2"); const r = s.a !== undefined && ((a > b && s.a <= s.b) || (a < b && s.a >= s.b)); s.a = a; s.b = b; return r; },
      rising: (s, n) => { const b = win(s, A(n, 0, "source"), A(n, 1, "length") + 1); if (!b) return false; for (let j = 1; j < b.length; j++) if (!(b[j] > b[j - 1])) return false; return true; },
      falling: (s, n) => { const b = win(s, A(n, 0, "source"), A(n, 1, "length") + 1); if (!b) return false; for (let j = 1; j < b.length; j++) if (!(b[j] < b[j - 1])) return false; return true; },
      barssince: (s, n) => { if (truthy(A(n, 0, "condition"))) s.c = 0; else if (s.c !== undefined) s.c++; return s.c === undefined ? NaN : s.c; },
      valuewhen: (s, n) => { if (truthy(A(n, 0, "condition"))) (s.v || (s.v = [])).push(A(n, 1, "source")); const k = A(n, 2, "occurrence", 0); return s.v && s.v.length > k ? s.v[s.v.length - 1 - k] : NaN; },
      vwap: (s, n) => { const x = A(n, 0, "source", series("hlc3", i)), v = series("volume", i), d = Math.floor(bars[i].time / 86400);
        if (s.d !== d) { s.d = d; s.pv = 0; s.v = 0; } s.pv += x * v; s.v += v; return s.v ? s.pv / s.v : x; },
      macd: (s, n) => { const x = A(n, 0, "source"); const m = ema(sub(s, "f"), x, A(n, 1, "fastlen")) - ema(sub(s, "s"), x, A(n, 2, "slowlen"));
        const sg = ema(sub(s, "g"), m, A(n, 3, "siglen")); return [m, sg, m - sg]; },
      dmi: (s, n) => { const len = A(n, 0, "diLength"), sm = A(n, 1, "adxSmoothing"), b = bars[i], p = bars[i - 1];
        if (!p) return [NaN, NaN, NaN];
        const u = b.high - p.high, d = p.low - b.low;
        const tr = rma(sub(s, "t"), series("ta.tr", i), len);
        const pd = rma(sub(s, "p"), u > d && u > 0 ? u : 0, len), md = rma(sub(s, "m"), d > u && d > 0 ? d : 0, len);
        const plus = tr ? 100 * pd / tr : NaN, minus = tr ? 100 * md / tr : NaN;
        const dx = plus + minus ? 100 * Math.abs(plus - minus) / (plus + minus) : 0;
        return [plus, minus, isNa(plus) ? NaN : rma(sub(s, "x"), dx, sm)]; },
      bb: (s, n) => { const x = A(n, 0, "series"), len = A(n, 1, "length"), mult = A(n, 2, "mult"); const b = win(s, x, len); if (!b) return [NaN, NaN, NaN];
        const m = smaW(b), sd = Math.sqrt(b.reduce((a, v) => a + (v - m) ** 2, 0) / b.length); return [m, m + mult * sd, m - mult * sd]; },
      supertrend: (s, n) => {
        const factor = A(n, 0, "factor"), len = A(n, 1, "atrPeriod"), b = bars[i], p = bars[i - 1];
        const atr = rma(sub(s, "a"), series("ta.tr", i), len), src = (b.high + b.low) / 2;
        let lower = src - factor * atr, upper = src + factor * atr;
        const pl = s.lower, pu = s.upper, pc = p ? p.close : NaN;
        lower = !isNa(pl) && !(lower > pl || pc < pl) ? pl : lower;
        upper = !isNa(pu) && !(upper < pu || pc > pu) ? pu : upper;
        let dir;
        if (isNa(s.patr)) dir = 1; else if (s.st === pu) dir = b.close > upper ? -1 : 1; else dir = b.close < lower ? 1 : -1;
        const stv = dir === -1 ? lower : upper;
        s.lower = lower; s.upper = upper; s.patr = atr; s.st = stv;
        return [isNa(atr) ? NaN : stv, isNa(atr) ? NaN : dir];
      },
    };

    function exec(list) {
      for (const s of list) {
        switch (s.k) {
          case "expr": ev(s.e); break;
          case "decl":
            if (s.isVar) { if (!(s.name in vars)) { vars[s.name] = []; varNames.add(s.name); vars[s.name][i] = ev(s.e); } }
            else (vars[s.name] || (vars[s.name] = []))[i] = ev(s.e);
            break;
          case "assign": {
            if (!(s.name in vars)) throw err(s.line, `"${s.name}" must be declared before using ${s.op}`);
            const v = ev(s.e), cur = vars[s.name][i];
            vars[s.name][i] = s.op === ":=" ? v : s.op === "+=" ? cur + v : s.op === "-=" ? cur - v : s.op === "*=" ? cur * v : cur / v;
            break;
          }
          case "tuple": { const v = ev(s.e); if (!Array.isArray(v)) throw err(s.line, "Right side does not return a tuple");
            s.names.forEach((nm, j) => { if (nm !== "_") (vars[nm] || (vars[nm] = []))[i] = v[j]; }); break; }
          case "if": if (truthy(ev(s.cond))) exec(s.body); else if (s.els) exec(s.els); break;
        }
      }
    }
    for (i = 0; i < N; i++) {
      for (const v of varNames) if (i > 0) vars[v][i] = vars[v][i - 1];
      exec(prog.ast);
    }
    return { meta: prog.meta, plots: Object.values(plots), hlines: Object.values(hlines), shapes, barcolors };
  }

  global.Pine = { compile, run };
})(window);
