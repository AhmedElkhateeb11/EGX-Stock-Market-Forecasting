"""The 101 Formulaic Alphas (Kakushadze 2016, Appendix A) as functions of AlphaInputs.

Each alpha is written as a direct transcription of its formula, using the operators
in operators.py. Interpretation choices (also listed in INTERPRETATION below):

- the paper's ternary 'c ? a : b'      -> where(c, a, b)  (NaN when c is unknown)
- comparisons used as numbers           -> 1.0 / 0.0, NaN when an input is NaN (B(...))
- 'x < a || x == a' (alphas 21, 24)     -> x <= a  (same truth table)
- '^'                                   -> power; a negative base with a fractional exponent gives NaN
- min(x, d) / max(x, d), integer d      -> ts_min / ts_max (paper's definition, e.g. alpha 29);
  min(x, y) / max(x, y), two panels     -> element-wise (alphas 71, 73, 76, 77, 82, 87, 88, 92, 96)
- vwap                                  -> (high + low + close) / 3 (no intraday data)
- adv{d}                                -> average daily traded value in EGP over d days, except
  where the formula sets it against volume itself (7, 17, 21, 39, 43, 47, 100): shares, so units match
- correlation over a constant window   -> 0 (see operators.correlation)
- IndClass.subindustry                  -> industry level (TradingView has no finer level)
- alpha 56 needs historical market cap  -> not available, skipped (UNAVAILABLE)
"""
from __future__ import annotations

import numpy as np

from . import operators as op
from .inputs import AlphaInputs

rank, delay, delta, scale, sign, log = op.rank, op.delay, op.delta, op.scale, op.sign, op.log
corr, cov, dl, sp = op.correlation, op.covariance, op.decay_linear, op.signedpower
ts_min, ts_max, ts_argmax, ts_argmin, ts_rank = op.ts_min, op.ts_max, op.ts_argmax, op.ts_argmin, op.ts_rank
tsum, product, stddev, where = op.ts_sum, op.ts_product, op.stddev, op.where
min_, max_ = op.min_, op.max_
B = op.as_float
absv = np.abs


def lt(x, y):
    return op.compare("<", x, y)


def le(x, y):
    return op.compare("<=", x, y)


def ge(x, y):
    return op.compare(">=", x, y)


def _ind(i: AlphaInputs, level: str):
    return lambda x: op.indneutralize(x, i.groups[level])


def _x46(c):
    """Shared sub-expression of alphas 46, 49, 51."""
    return ((delay(c, 20) - delay(c, 10)) / 10) - ((delay(c, 10) - c) / 10)


# ----------------------------------------------------------------------------- 1-25
def alpha001(i):
    r, c = i.returns, i.close
    return rank(ts_argmax(sp(where(lt(r, 0), stddev(r, 20), c), 2.), 5)) - 0.5

def alpha002(i):
    return -1 * corr(rank(delta(log(i.volume), 2)), rank((i.close - i.open) / i.open), 6)

def alpha003(i):
    return -1 * corr(rank(i.open), rank(i.volume), 10)

def alpha004(i):
    return -1 * ts_rank(rank(i.low), 9)

def alpha005(i):
    return rank(i.open - tsum(i.vwap, 10) / 10) * (-1 * absv(rank(i.close - i.vwap)))

def alpha006(i):
    return -1 * corr(i.open, i.volume, 10)

def alpha007(i):
    c = i.close
    return where(lt(i.adv_shares(20), i.volume), (-1 * ts_rank(absv(delta(c, 7)), 60)) * sign(delta(c, 7)), -1)

def alpha008(i):
    x = tsum(i.open, 5) * tsum(i.returns, 5)
    return -1 * rank(x - delay(x, 10))

def alpha009(i):
    d1 = delta(i.close, 1)
    return where(lt(0, ts_min(d1, 5)), d1, where(lt(ts_max(d1, 5), 0), d1, -1 * d1))

def alpha010(i):
    d1 = delta(i.close, 1)
    return rank(where(lt(0, ts_min(d1, 4)), d1, where(lt(ts_max(d1, 4), 0), d1, -1 * d1)))

def alpha011(i):
    x = i.vwap - i.close
    return (rank(ts_max(x, 3)) + rank(ts_min(x, 3))) * rank(delta(i.volume, 3))

def alpha012(i):
    return sign(delta(i.volume, 1)) * (-1 * delta(i.close, 1))

def alpha013(i):
    return -1 * rank(cov(rank(i.close), rank(i.volume), 5))

def alpha014(i):
    return (-1 * rank(delta(i.returns, 3))) * corr(i.open, i.volume, 10)

def alpha015(i):
    return -1 * tsum(rank(corr(rank(i.high), rank(i.volume), 3)), 3)

def alpha016(i):
    return -1 * rank(cov(rank(i.high), rank(i.volume), 5))

def alpha017(i):
    c = i.close
    return ((-1 * rank(ts_rank(c, 10))) * rank(delta(delta(c, 1), 1))) * rank(ts_rank(i.volume / i.adv_shares(20), 5))

def alpha018(i):
    c, o = i.close, i.open
    return -1 * rank((stddev(absv(c - o), 5) + (c - o)) + corr(c, o, 10))

def alpha019(i):
    c = i.close
    return (-1 * sign((c - delay(c, 7)) + delta(c, 7))) * (1 + rank(1 + tsum(i.returns, 250)))

def alpha020(i):
    o = i.open
    return ((-1 * rank(o - delay(i.high, 1))) * rank(o - delay(i.close, 1))) * rank(o - delay(i.low, 1))

def alpha021(i):
    c = i.close
    m8, s8, m2, rv = tsum(c, 8) / 8, stddev(c, 8), tsum(c, 2) / 2, i.volume / i.adv_shares(20)
    return where(lt(m8 + s8, m2), -1, where(lt(m2, m8 - s8), 1, where(ge(rv, 1), 1, -1)))

def alpha022(i):
    return -1 * (delta(corr(i.high, i.volume, 5), 5) * rank(stddev(i.close, 20)))

def alpha023(i):
    h = i.high
    return where(lt(tsum(h, 20) / 20, h), -1 * delta(h, 2), 0)

def alpha024(i):
    c = i.close
    x = delta(tsum(c, 100) / 100, 100) / delay(c, 100)
    return where(le(x, 0.05), -1 * (c - ts_min(c, 100)), -1 * delta(c, 3))

def alpha025(i):
    return rank((((-1 * i.returns) * i.adv(20)) * i.vwap) * (i.high - i.close))


# ----------------------------------------------------------------------------- 26-50
def alpha026(i):
    return -1 * ts_max(corr(ts_rank(i.volume, 5), ts_rank(i.high, 5), 5), 3)

def alpha027(i):
    return where(lt(0.5, rank(tsum(corr(rank(i.volume), rank(i.vwap), 6), 2) / 2.0)), -1, 1)

def alpha028(i):
    return scale((corr(i.adv(20), i.low, 5) + (i.high + i.low) / 2) - i.close)

def alpha029(i):
    inner = rank(rank(-1 * rank(delta(i.close - 1, 5))))
    x = product(rank(rank(scale(log(tsum(ts_min(inner, 2), 1))))), 1)
    return min_(x, 5) + ts_rank(delay(-1 * i.returns, 6), 5)

def alpha030(i):
    c, v = i.close, i.volume
    s = (sign(c - delay(c, 1)) + sign(delay(c, 1) - delay(c, 2))) + sign(delay(c, 2) - delay(c, 3))
    return ((1.0 - rank(s)) * tsum(v, 5)) / tsum(v, 20)

def alpha031(i):
    c = i.close
    return ((rank(rank(rank(dl(-1 * rank(rank(delta(c, 10))), 10)))) + rank(-1 * delta(c, 3)))
            + sign(scale(corr(i.adv(20), i.low, 12))))

def alpha032(i):
    c = i.close
    return scale(tsum(c, 7) / 7 - c) + 20 * scale(corr(i.vwap, delay(c, 5), 230))

def alpha033(i):
    return rank(-1 * ((1 - (i.open / i.close)) ** 1))

def alpha034(i):
    r = i.returns
    return rank((1 - rank(stddev(r, 2) / stddev(r, 5))) + (1 - rank(delta(i.close, 1))))

def alpha035(i):
    return (ts_rank(i.volume, 32) * (1 - ts_rank((i.close + i.high) - i.low, 16))) * (1 - ts_rank(i.returns, 32))

def alpha036(i):
    c, o = i.close, i.open
    return ((((2.21 * rank(corr(c - o, delay(i.volume, 1), 15))) + (0.7 * rank(o - c)))
             + (0.73 * rank(ts_rank(delay(-1 * i.returns, 6), 5))))
            + rank(absv(corr(i.vwap, i.adv(20), 6)))) + (0.6 * rank((tsum(c, 200) / 200 - o) * (c - o)))

def alpha037(i):
    return rank(corr(delay(i.open - i.close, 1), i.close, 200)) + rank(i.open - i.close)

def alpha038(i):
    return (-1 * rank(ts_rank(i.close, 10))) * rank(i.close / i.open)

def alpha039(i):
    return ((-1 * rank(delta(i.close, 7) * (1 - rank(dl(i.volume / i.adv_shares(20), 9)))))
            * (1 + rank(tsum(i.returns, 250))))

def alpha040(i):
    return (-1 * rank(stddev(i.high, 10))) * corr(i.high, i.volume, 10)

def alpha041(i):
    return ((i.high * i.low) ** 0.5) - i.vwap

def alpha042(i):
    return rank(i.vwap - i.close) / rank(i.vwap + i.close)

def alpha043(i):
    return ts_rank(i.volume / i.adv_shares(20), 20) * ts_rank(-1 * delta(i.close, 7), 8)

def alpha044(i):
    return -1 * corr(i.high, rank(i.volume), 5)

def alpha045(i):
    c = i.close
    return -1 * ((rank(tsum(delay(c, 5), 20) / 20) * corr(c, i.volume, 2))
                 * rank(corr(tsum(c, 5), tsum(c, 20), 2)))

def alpha046(i):
    c = i.close
    x = _x46(c)
    return where(lt(0.25, x), -1, where(lt(x, 0), 1, (-1 * 1) * (c - delay(c, 1))))

def alpha047(i):
    c, h = i.close, i.high
    return ((((rank(1 / c) * i.volume) / i.adv_shares(20)) * ((h * rank(h - c)) / (tsum(h, 5) / 5)))
            - rank(i.vwap - delay(i.vwap, 5)))

def alpha048(i):
    c = i.close
    ind = _ind(i, "subindustry")
    return (ind((corr(delta(c, 1), delta(delay(c, 1), 1), 250) * delta(c, 1)) / c)
            / tsum((delta(c, 1) / delay(c, 1)) ** 2, 250))

def alpha049(i):
    c = i.close
    return where(lt(_x46(c), -1 * 0.1), 1, (-1 * 1) * (c - delay(c, 1)))

def alpha050(i):
    return -1 * ts_max(rank(corr(rank(i.volume), rank(i.vwap), 5)), 5)


# ----------------------------------------------------------------------------- 51-75
def alpha051(i):
    c = i.close
    return where(lt(_x46(c), -1 * 0.05), 1, (-1 * 1) * (c - delay(c, 1)))

def alpha052(i):
    lo = i.low
    return ((((-1 * ts_min(lo, 5)) + delay(ts_min(lo, 5), 5))
             * rank((tsum(i.returns, 240) - tsum(i.returns, 20)) / 220)) * ts_rank(i.volume, 5))

def alpha053(i):
    c, lo, h = i.close, i.low, i.high
    return -1 * delta(((c - lo) - (h - c)) / (c - lo), 9)

def alpha054(i):
    c, lo, h, o = i.close, i.low, i.high, i.open
    return (-1 * ((lo - c) * (o ** 5))) / ((lo - h) * (c ** 5))

def alpha055(i):
    c, lo, h = i.close, i.low, i.high
    return -1 * corr(rank((c - ts_min(lo, 12)) / (ts_max(h, 12) - ts_min(lo, 12))), rank(i.volume), 6)

def alpha057(i):
    return 0 - (1 * ((i.close - i.vwap) / dl(rank(ts_argmax(i.close, 30)), 2)))

def alpha058(i):
    ind = _ind(i, "sector")
    return -1 * ts_rank(dl(corr(ind(i.vwap), i.volume, 3.92795), 7.89291), 5.50322)

def alpha059(i):
    ind = _ind(i, "industry")
    vw = i.vwap
    return -1 * ts_rank(dl(corr(ind((vw * 0.728317) + (vw * (1 - 0.728317))), i.volume, 4.25197), 16.2289), 8.19648)

def alpha060(i):
    c, lo, h = i.close, i.low, i.high
    return 0 - (1 * ((2 * scale(rank((((c - lo) - (h - c)) / (h - lo)) * i.volume)))
                     - scale(rank(ts_argmax(c, 10)))))

def alpha061(i):
    vw = i.vwap
    return B(lt(rank(vw - ts_min(vw, 16.1219)), rank(corr(vw, i.adv(180), 17.9282))))

def alpha062(i):
    o = i.open
    inner = B(lt(rank(o) + rank(o), rank((i.high + i.low) / 2) + rank(i.high)))
    return B(lt(rank(corr(i.vwap, tsum(i.adv(20), 22.4101), 9.91009)), rank(inner))) * -1

def alpha063(i):
    ind = _ind(i, "industry")
    x = i.vwap * 0.318108 + i.open * (1 - 0.318108)
    return (rank(dl(delta(ind(i.close), 2.25164), 8.22237))
            - rank(dl(corr(x, tsum(i.adv(180), 37.2467), 13.557), 12.2883))) * -1

def alpha064(i):
    x = i.open * 0.178404 + i.low * (1 - 0.178404)
    y = ((i.high + i.low) / 2) * 0.178404 + i.vwap * (1 - 0.178404)
    return B(lt(rank(corr(tsum(x, 12.7054), tsum(i.adv(120), 12.7054), 16.6208)), rank(delta(y, 3.69741)))) * -1

def alpha065(i):
    x = i.open * 0.00817205 + i.vwap * (1 - 0.00817205)
    return B(lt(rank(corr(x, tsum(i.adv(60), 8.6911), 6.40374)), rank(i.open - ts_min(i.open, 13.635)))) * -1

def alpha066(i):
    lo = i.low
    x = ((lo * 0.96633) + (lo * (1 - 0.96633))) - i.vwap
    return (rank(dl(delta(i.vwap, 3.51013), 7.23052))
            + ts_rank(dl(x / (i.open - (i.high + lo) / 2), 11.4157), 6.72611)) * -1

def alpha067(i):
    h = i.high
    return (rank(h - ts_min(h, 2.14593))
            ** rank(corr(_ind(i, "sector")(i.vwap), _ind(i, "subindustry")(i.adv(20)), 6.02936))) * -1

def alpha068(i):
    x = i.close * 0.518371 + i.low * (1 - 0.518371)
    return B(lt(ts_rank(corr(rank(i.high), rank(i.adv(15)), 8.91644), 13.9333), rank(delta(x, 1.06157)))) * -1

def alpha069(i):
    x = i.close * 0.490655 + i.vwap * (1 - 0.490655)
    return (rank(ts_max(delta(_ind(i, "industry")(i.vwap), 2.72412), 4.79344))
            ** ts_rank(corr(x, i.adv(20), 4.92416), 9.0615)) * -1

def alpha070(i):
    return (rank(delta(i.vwap, 1.29456))
            ** ts_rank(corr(_ind(i, "industry")(i.close), i.adv(50), 17.8256), 17.9171)) * -1

def alpha071(i):
    a = ts_rank(dl(corr(ts_rank(i.close, 3.43976), ts_rank(i.adv(180), 12.0647), 18.0175), 4.20501), 15.6948)
    b = ts_rank(dl(rank((i.low + i.open) - (i.vwap + i.vwap)) ** 2, 16.4662), 4.4388)
    return max_(a, b)

def alpha072(i):
    return (rank(dl(corr((i.high + i.low) / 2, i.adv(40), 8.93345), 10.1519))
            / rank(dl(corr(ts_rank(i.vwap, 3.72469), ts_rank(i.volume, 18.5188), 6.86671), 2.95011)))

def alpha073(i):
    x = i.open * 0.147155 + i.low * (1 - 0.147155)
    a = rank(dl(delta(i.vwap, 4.72775), 2.91864))
    b = ts_rank(dl((delta(x, 2.03608) / x) * -1, 3.33829), 16.7411)
    return max_(a, b) * -1

def alpha074(i):
    x = i.high * 0.0261661 + i.vwap * (1 - 0.0261661)
    return B(lt(rank(corr(i.close, tsum(i.adv(30), 37.4843), 15.1365)),
                rank(corr(rank(x), rank(i.volume), 11.4791)))) * -1

def alpha075(i):
    return B(lt(rank(corr(i.vwap, i.volume, 4.24304)), rank(corr(rank(i.low), rank(i.adv(50)), 12.4413))))


# ----------------------------------------------------------------------------- 76-101
def alpha076(i):
    a = rank(dl(delta(i.vwap, 1.24383), 11.8259))
    b = ts_rank(dl(ts_rank(corr(_ind(i, "sector")(i.low), i.adv(81), 8.14941), 19.569), 17.1543), 19.383)
    return max_(a, b) * -1

def alpha077(i):
    h, lo = i.high, i.low
    a = rank(dl((((h + lo) / 2) + h) - (i.vwap + h), 20.0451))
    b = rank(dl(corr((h + lo) / 2, i.adv(40), 3.1614), 5.64125))
    return min_(a, b)

def alpha078(i):
    x = i.low * 0.352233 + i.vwap * (1 - 0.352233)
    return (rank(corr(tsum(x, 19.7428), tsum(i.adv(40), 19.7428), 6.83313))
            ** rank(corr(rank(i.vwap), rank(i.volume), 5.77492)))

def alpha079(i):
    x = i.close * 0.60733 + i.open * (1 - 0.60733)
    return B(lt(rank(delta(_ind(i, "sector")(x), 1.23438)),
                rank(corr(ts_rank(i.vwap, 3.60973), ts_rank(i.adv(150), 9.18637), 14.6644))))

def alpha080(i):
    x = i.open * 0.868128 + i.high * (1 - 0.868128)
    return (rank(sign(delta(_ind(i, "industry")(x), 4.04545)))
            ** ts_rank(corr(i.high, i.adv(10), 5.11456), 5.53756)) * -1

def alpha081(i):
    a = rank(log(product(rank(rank(corr(i.vwap, tsum(i.adv(10), 49.6054), 8.47743)) ** 4), 14.9655)))
    return B(lt(a, rank(corr(rank(i.vwap), rank(i.volume), 5.07914)))) * -1

def alpha082(i):
    o = i.open
    a = rank(dl(delta(o, 1.46063), 14.8717))
    b = ts_rank(dl(corr(_ind(i, "sector")(i.volume), (o * 0.634196) + (o * (1 - 0.634196)), 17.4842), 6.92131), 13.4283)
    return min_(a, b) * -1

def alpha083(i):
    c = i.close
    x = (i.high - i.low) / (tsum(c, 5) / 5)
    return (rank(delay(x, 2)) * rank(rank(i.volume))) / (x / (i.vwap - c))

def alpha084(i):
    return sp(ts_rank(i.vwap - ts_max(i.vwap, 15.3217), 20.7127), delta(i.close, 4.96796))

def alpha085(i):
    x = i.high * 0.876703 + i.close * (1 - 0.876703)
    return (rank(corr(x, i.adv(30), 9.61331))
            ** rank(corr(ts_rank((i.high + i.low) / 2, 3.70596), ts_rank(i.volume, 10.1595), 7.11408)))

def alpha086(i):
    return B(lt(ts_rank(corr(i.close, tsum(i.adv(20), 14.7444), 6.00049), 20.4195),
                rank((i.open + i.close) - (i.vwap + i.open)))) * -1

def alpha087(i):
    x = i.close * 0.369701 + i.vwap * (1 - 0.369701)
    a = rank(dl(delta(x, 1.91233), 2.65461))
    b = ts_rank(dl(absv(corr(_ind(i, "industry")(i.adv(81)), i.close, 13.4132)), 4.89768), 14.4535)
    return max_(a, b) * -1

def alpha088(i):
    a = rank(dl((rank(i.open) + rank(i.low)) - (rank(i.high) + rank(i.close)), 8.06882))
    b = ts_rank(dl(corr(ts_rank(i.close, 8.44728), ts_rank(i.adv(60), 20.6966), 8.01266), 6.65053), 2.61957)
    return min_(a, b)

def alpha089(i):
    lo = i.low
    a = ts_rank(dl(corr((lo * 0.967285) + (lo * (1 - 0.967285)), i.adv(10), 6.94279), 5.51607), 3.79744)
    b = ts_rank(dl(delta(_ind(i, "industry")(i.vwap), 3.48158), 10.1466), 15.3012)
    return a - b

def alpha090(i):
    return (rank(i.close - ts_max(i.close, 4.66719))
            ** ts_rank(corr(_ind(i, "subindustry")(i.adv(40)), i.low, 5.38375), 3.21856)) * -1

def alpha091(i):
    a = ts_rank(dl(dl(corr(_ind(i, "industry")(i.close), i.volume, 9.74928), 16.398), 3.83219), 4.8667)
    b = rank(dl(corr(i.vwap, i.adv(30), 4.01303), 2.6809))
    return (a - b) * -1

def alpha092(i):
    a = ts_rank(dl(B(lt(((i.high + i.low) / 2) + i.close, i.low + i.open)), 14.7221), 18.8683)
    b = ts_rank(dl(corr(rank(i.low), rank(i.adv(30)), 7.58555), 6.94024), 6.80584)
    return min_(a, b)

def alpha093(i):
    x = i.close * 0.524434 + i.vwap * (1 - 0.524434)
    return (ts_rank(dl(corr(_ind(i, "industry")(i.vwap), i.adv(81), 17.4193), 19.848), 7.54455)
            / rank(dl(delta(x, 2.77377), 16.2664)))

def alpha094(i):
    vw = i.vwap
    return (rank(vw - ts_min(vw, 11.5783))
            ** ts_rank(corr(ts_rank(vw, 19.6462), ts_rank(i.adv(60), 4.02992), 18.0926), 2.70756)) * -1

def alpha095(i):
    hl2 = (i.high + i.low) / 2
    return B(lt(rank(i.open - ts_min(i.open, 12.4105)),
                ts_rank(rank(corr(tsum(hl2, 19.1351), tsum(i.adv(40), 19.1351), 12.8742)) ** 5, 11.7584)))

def alpha096(i):
    a = ts_rank(dl(corr(rank(i.vwap), rank(i.volume), 3.83878), 4.16783), 8.38151)
    b = ts_rank(dl(ts_argmax(corr(ts_rank(i.close, 7.45404), ts_rank(i.adv(60), 4.13242), 3.65459), 12.6556),
                   14.0365), 13.4143)
    return max_(a, b) * -1

def alpha097(i):
    x = i.low * 0.721001 + i.vwap * (1 - 0.721001)
    a = rank(dl(delta(_ind(i, "industry")(x), 3.3705), 20.4523))
    b = ts_rank(dl(ts_rank(corr(ts_rank(i.low, 7.87871), ts_rank(i.adv(60), 17.255), 4.97547), 18.5925),
                   15.7152), 6.71659)
    return (a - b) * -1

def alpha098(i):
    a = rank(dl(corr(i.vwap, tsum(i.adv(5), 26.4719), 4.58418), 7.18088))
    b = rank(dl(ts_rank(ts_argmin(corr(rank(i.open), rank(i.adv(15)), 20.8187), 8.62571), 6.95668), 8.07206))
    return a - b

def alpha099(i):
    hl2 = (i.high + i.low) / 2
    return B(lt(rank(corr(tsum(hl2, 19.8975), tsum(i.adv(60), 19.8975), 8.8136)),
                rank(corr(i.low, i.volume, 6.28259)))) * -1

def alpha100(i):
    c, lo, h, v = i.close, i.low, i.high, i.volume
    ind = _ind(i, "subindustry")
    a = 1.5 * scale(ind(ind(rank((((c - lo) - (h - c)) / (h - lo)) * v))))
    b = scale(ind(corr(c, rank(i.adv(20)), 5) - rank(ts_argmin(c, 30))))
    return 0 - (1 * ((a - b) * (v / i.adv_shares(20))))

def alpha101(i):
    return (i.close - i.open) / ((i.high - i.low) + .001)


ALPHAS = {f"alpha{n:03d}": globals()[f"alpha{n:03d}"] for n in range(1, 102) if n != 56}
UNAVAILABLE = {"alpha056": "needs historical market capitalisation (only today's value is available)"}
INDUSTRY_NEUTRALIZED = [48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100]
