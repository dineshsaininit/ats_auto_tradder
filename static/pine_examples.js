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
"Book: Golden Cross 50/200": `//@version=5
// CFI Complete Guide to Trading - strategy 1: long while SMA50 > SMA200, short while below
indicator("Golden / Death Cross", overlay=true)
fast = ta.sma(close, 50)
slow = ta.sma(close, 200)
plot(fast, "SMA 50", color=color.blue, linewidth=2)
plot(slow, "SMA 200", color=color.red, linewidth=2)
plotshape(ta.crossover(fast, slow), "Golden cross", location=location.belowbar, color=color.green, style=shape.labelup, text="GOLDEN")
plotshape(ta.crossunder(fast, slow), "Death cross", location=location.abovebar, color=color.red, style=shape.labeldown, text="DEATH")`,
"Book: EMA 5-8-13": `//@version=5
// CFI strategy 2: 5 EMA crossing the 13 EMA; a fanned-out stack = strong trend, tangled = range
indicator("EMA 5-8-13", overlay=true)
e5 = ta.ema(close, 5)
e8 = ta.ema(close, 8)
e13 = ta.ema(close, 13)
plot(e5, "EMA 5", color=color.aqua)
plot(e8, "EMA 8", color=color.orange)
plot(e13, "EMA 13", color=color.red)
plotshape(ta.crossover(e5, e13), "Buy", location=location.belowbar, color=color.green, style=shape.labelup, text="BUY")
plotshape(ta.crossunder(e5, e13), "Sell", location=location.abovebar, color=color.red, style=shape.labeldown, text="SELL")`,
"Book: ADX Trend": `//@version=5
// CFI strategy 3 (Welles Wilder): ADX > 25 = trend, follow the stronger DI; ADX < 25 = stand aside
indicator("ADX Trend", overlay=false)
[plusDI, minusDI, adx] = ta.dmi(14, 14)
plot(adx, "ADX", color=color.white, linewidth=2)
plot(plusDI, "+DI", color=color.green)
plot(minusDI, "-DI", color=color.red)
hline(25, "Trend threshold", color=color.gray)
hline(20, "Range", color=color.gray)`,
"Book: Pin Bar Reversal": `//@version=5
// CFI pin-bar scalping: tail >= 2x body, small opposite wick, price stretched away from EMA 10 & 21
indicator("Pin Bar Reversal", overlay=true)
e10 = ta.ema(close, 10)
e21 = ta.ema(close, 21)
body = math.abs(close - open)
rng = high - low
upper = high - math.max(open, close)
lower = math.min(open, close) - low
bull = lower >= 2 * body and upper <= 0.2 * rng and close[1] < math.min(e10, e21)
bear = upper >= 2 * body and lower <= 0.2 * rng and close[1] > math.max(e10, e21)
plot(e10, "EMA 10", color=color.orange)
plot(e21, "EMA 21", color=color.blue)
plotshape(bull, "Bullish pin", location=location.belowbar, color=color.green, style=shape.labelup, text="PIN")
plotshape(bear, "Bearish pin", location=location.abovebar, color=color.red, style=shape.labeldown, text="PIN")`,
"Book: 10-Bar Breakout + Trend": `//@version=5
// CFI commodity example: buy a new 10-bar high / sell a new 10-bar low, ONLY in the direction of the trend
indicator("10-Bar Breakout with Trend Filter", overlay=true)
hh = ta.highest(high, 10)
ll = ta.lowest(low, 10)
trendUp = ta.sma(close, 50) > ta.sma(close, 200)
plot(hh[1], "10-bar high", color=color.green, style=plot.style_linebr)
plot(ll[1], "10-bar low", color=color.red, style=plot.style_linebr)
plotshape(close > hh[1] and trendUp, "Buy", location=location.belowbar, color=color.green, style=shape.labelup, text="BUY")
plotshape(close < ll[1] and not trendUp, "Sell", location=location.abovebar, color=color.red, style=shape.labeldown, text="SELL")`,
"Book: MACD Crossover": `//@version=5
// CFI: MACD (12, 26, 9) crossing its signal line
indicator("MACD Crossover", overlay=true)
[m, sig, hist] = ta.macd(close, 12, 26, 9)
plotshape(ta.crossover(m, sig), "MACD buy", location=location.belowbar, color=color.green, style=shape.triangleup)
plotshape(ta.crossunder(m, sig), "MACD sell", location=location.abovebar, color=color.red, style=shape.triangledown)`,
"Book: Candlestick Reversals": `//@version=5
// Fidelity deck: engulfing, piercing line / dark cloud cover, dragonfly / gravestone doji
indicator("Candlestick Reversals", overlay=true)
body = math.abs(close - open)
rng = high - low
bullEng = close[1] < open[1] and close > open and open <= close[1] and close >= open[1]
bearEng = close[1] > open[1] and close < open and open >= close[1] and close <= open[1]
piercing = close[1] < open[1] and close > open and open < low[1] and close > (open[1] + close[1]) / 2 and close < open[1]
darkCloud = close[1] > open[1] and close < open and open > high[1] and close < (open[1] + close[1]) / 2 and close > open[1]
doji = body <= 0.1 * rng
dragonfly = doji and math.min(open, close) - low >= 0.7 * rng
gravestone = doji and high - math.max(open, close) >= 0.7 * rng
plotshape(bullEng, "Bullish engulfing", location=location.belowbar, color=color.green, style=shape.labelup, text="ENG")
plotshape(bearEng, "Bearish engulfing", location=location.abovebar, color=color.red, style=shape.labeldown, text="ENG")
plotshape(piercing, "Piercing", location=location.belowbar, color=color.lime, style=shape.triangleup)
plotshape(darkCloud, "Dark cloud", location=location.abovebar, color=color.orange, style=shape.triangledown)
plotshape(dragonfly, "Dragonfly doji", location=location.belowbar, color=color.teal, style=shape.circle)
plotshape(gravestone, "Gravestone doji", location=location.abovebar, color=color.maroon, style=shape.circle)`,
"Book: NR4 / Inside Bar": `//@version=5
// Fidelity volatility patterns: narrow-range (NR4) or inside bar, then trade the break of its high/low
indicator("NR4 / Inside Bar Breakout", overlay=true)
r = high - low
nr4 = r < r[1] and r < r[2] and r < r[3]
inside = high <= high[1] and low >= low[1]
setup = nr4 or inside
plotshape(setup, "Squeeze", location=location.abovebar, color=color.yellow, style=shape.circle)
plotshape(setup[1] and close > high[1], "Break up", location=location.belowbar, color=color.green, style=shape.labelup, text="UP")
plotshape(setup[1] and close < low[1], "Break down", location=location.abovebar, color=color.red, style=shape.labeldown, text="DN")`,
};
if (typeof module !== "undefined") module.exports = PINE_EXAMPLES;
