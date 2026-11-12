// Example Pine scripts shipped with the portal (also used by the Node test)
const PINE_EXAMPLES = {
"Supertrend": `//@version=5
indicator("Supertrend", overlay=true)
factor = input.float(3.0, "Factor")
atrLen = input.int(10, "ATR length")
[st, dir] = ta.supertrend(factor, atrLen)
plot(dir < 0 ? st : na, "Up trend", color=color.green, linewidth=2, style=plot.style_linebr)
plot(dir > 0 ? st : na, "Down trend", color=color.red, linewidth=2, style=plot.style_linebr)
plotshape(dir < 0 and dir[1] > 0, "Buy", location=location.belowbar, color=color.green, style=shape.labelup, text="BUY")
plotshape(dir > 0 and dir[1] < 0, "Sell", location=location.abovebar, color=color.red, style=shape.labeldown, text="SELL")`,
"RSI": `//@version=5
indicator("RSI", overlay=false)
len = input.int(14, "Length")
r = ta.rsi(close, len)
plot(r, "RSI", color=color.purple, linewidth=2)
hline(70, "Overbought", color=color.red)
hline(50, "Middle", color=color.gray)
hline(30, "Oversold", color=color.green)`,
"MACD": `//@version=5
indicator("MACD", overlay=false)
[macdLine, signal, hist] = ta.macd(close, 12, 26, 9)
plot(hist, "Histogram", color = hist >= 0 ? (hist >= hist[1] ? #26A69A : #B2DFDB) : (hist < hist[1] ? #FF5252 : #FFCDD2), style=plot.style_columns)
plot(macdLine, "MACD", color=#2962FF)
plot(signal, "Signal", color=#FF6D00)
hline(0, "Zero", color=color.gray)`,
"EMA Cross": `//@version=5
indicator("EMA Cross", overlay=true)
fast = ta.ema(close, input.int(9, "Fast"))
slow = ta.ema(close, input.int(21, "Slow"))
plot(fast, "Fast EMA", color=color.orange)
plot(slow, "Slow EMA", color=color.blue, linewidth=2)
plotshape(ta.crossover(fast, slow), "Bull cross", location=location.belowbar, color=color.green, style=shape.triangleup, text="▲")
plotshape(ta.crossunder(fast, slow), "Bear cross", location=location.abovebar, color=color.red, style=shape.triangledown, text="▼")
barcolor(close > slow ? color.new(color.green, 0) : color.new(color.red, 0))`,
"Volume Spike": `//@version=5
indicator("Volume Spike", overlay=true)
mult = input.float(2.5, "Spike x average")
avgVol = ta.sma(volume, 20)
spike = volume > avgVol * mult
var int count = 0
if spike
    count := count + 1
plotshape(spike and close >= open, "Buy spike", location=location.belowbar, color=color.lime, style=shape.circle)
plotshape(spike and close < open, "Sell spike", location=location.abovebar, color=color.fuchsia, style=shape.circle)`,
};
if (typeof module !== "undefined") module.exports = PINE_EXAMPLES;
