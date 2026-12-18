#!/usr/bin/env python3
"""Tracking stats of the dashboard's Howell-style liquidity model against seed/howell_published.csv.

Usage: python3 howell_validate.py [--json]
Reports correlation of levels (USD GL proxy vs published GL $trn, GLI vs published GLI), of YoY, of
3m-annualised growth, phase agreement %, and the lead/lag (weeks) that maximises correlation.
Small n: published points are sparse (see n in each line). No claim of replication is made beyond these.
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import howell_liquidity as hl

CSV = Path(__file__).parent / "seed" / "howell_published.csv"


def _corr(a, b):
    n = len(a)
    if n < 5:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    return None if va == 0 or vb == 0 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def run() -> dict:
    hist = hl.history()
    wk = [dt.date.fromisoformat(h["date"]) for h in hist]
    rows = list(csv.DictReader(open(CSV)))

    def idx(d):  # last weekly point on or before d
        i = max((k for k, w in enumerate(wk) if w <= d), default=None)
        return i

    gl = [h.get("gl_proxy_bn") for h in hist]
    out = {}

    def pairs(col, fn, shift=0):
        a, b = [], []
        for r in rows:
            v = _f(r.get(col))
            if v is None:
                continue
            d = dt.date.fromisoformat(r["date"])
            i = idx(d)
            if i is None or i - shift < 0 or i - shift >= len(hist):
                continue
            x = fn(i - shift)
            if x is None:
                continue
            a.append(x)
            b.append(v)
        return a, b

    def yoy(i):
        return None if i < 52 or not gl[i] or not gl[i - 52] else 100 * (gl[i] / gl[i - 52] - 1)

    def g3(i):
        return None if i < 13 or not gl[i] or not gl[i - 13] else 100 * 4.33 * math.log(gl[i] / gl[i - 13])

    for name, col, fn in (("level_usd_vs_gl_usd_trn", "gl_usd_trn", lambda i: gl[i] / 1000 if gl[i] else None),
                          ("gli_vs_gli_index", "gli_index", lambda i: hist[i].get("gli")),
                          ("yoy_vs_yoy_pct", "yoy_pct", yoy),
                          ("g3m_vs_g3m_ann_pct", "g3m_ann_pct", g3)):
        a, b = pairs(col, fn)
        out[name] = {"corr": None if _corr(a, b) is None else round(_corr(a, b), 3), "n": len(a)}
    # phase agreement vs published phase labels
    ok = n = 0
    for r in rows:
        ph = (r.get("phase") or "").strip()
        if ph not in ("Rebound", "Calm", "Speculation", "Turbulence"):
            continue
        i = idx(dt.date.fromisoformat(r["date"]))
        if i is None:
            continue
        n += 1
        ok += hist[i].get("phase") == ph
    out["phase_agreement"] = {"pct": round(100 * ok / n, 1) if n else None, "n": n}
    # direction: published +1/-1/0 vs 13w change in GLI
    ok = n = 0
    for r in rows:
        dv = _f(r.get("direction"))
        if dv in (None, 0):
            continue
        i = idx(dt.date.fromisoformat(r["date"]))
        if i is None or i < 13 or hist[i].get("gli") is None or hist[i - 13].get("gli") is None:
            continue
        n += 1
        ok += (hist[i]["gli"] - hist[i - 13]["gli"] > 0) == (dv > 0)
    out["direction_agreement"] = {"pct": round(100 * ok / n, 1) if n else None, "n": n}
    # lead/lag on GLI index and g3m: shift our series by k weeks; k>0 = ours lags published input (we use older data)
    for col, key, fn in (("gli_index", "gli", lambda i: hist[i].get("gli")), ("g3m_ann_pct", "g3m", g3),
                         ("yoy_pct", "yoy", yoy)):
        best = None
        for k in range(-26, 27):
            a, b = pairs(col, fn, shift=k)
            c = _corr(a, b)
            if c is not None and (best is None or c > best[1]):
                best = (k, c, len(a))
        out["leadlag_" + key] = None if best is None else {
            "best_shift_weeks": best[0], "corr": round(best[1], 3), "n": best[2],
            "note": "positive = published series is matched by our value k weeks EARLIER (we lead); negative = we lag"}
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=1))
