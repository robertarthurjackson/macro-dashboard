"""Backtest for the Stress & Auctions regime scores.

Question: do the six regime scores (and their changes) say anything about what
happens NEXT in the assets they should matter for?

Pipeline
--------
1. Fetch every non-stub indicator in stress_indicators.CATALOG with a longer
   history (START pushed back to 2000 where the source allows it).
2. Rebuild a weekly (Friday) regime-score history that is point-in-time:
   on each Friday, an indicator only "sees" observations that would have been
   published by then (approximate release lags by frequency), and its stress
   percentile is ranked within its own trailing 10y of those observations
   (>= 3y required).  Weights / facility rules / policy floor reuse
   stress_regime so the history is the same recipe as the live score.
3. Forward targets: 4w and 13w forward changes in assets each regime should
   matter for (TLT, 2s30s, KBE-SPY, HYG-IEF, SPY, VIX ...).
4. Tests per regime x signal x target:
     - rank IC (Spearman) of signal vs forward change, full sample and halves
     - level buckets (calm/elevated/high/extreme): mean fwd change, hit rate
     - event study: first week entering 'extreme' (75+) after 8 calm weeks
   Overlapping forward windows overstate significance, so we report an
   effective sample size n_eff = n_weeks / horizon_weeks and a t-stat on it.

Output: research/backtest.json (+ console report).  With --publish it is also
written to site/data/stress/backtest.json for the page.

Run:  .venv/bin/python stress_backtest.py [--refresh] [--publish]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import stress_indicators as si
import stress_regime as sr
from stress_common import ROOT, dump, fred_series, now_iso

logger = logging.getLogger("stress.backtest")

CACHE = ROOT / ".cache" / "stress_backtest_raw.pkl"
OUT = ROOT / "research" / "backtest.json"

FETCH_START = "2000-01-01"
GRID_START = "2008-01-04"
STATS_YEARS = 10
MIN_YEARS = 3
Z_YEARS = 3
# conservative publication lags (calendar days) so the history has no look-ahead
RELEASE_LAG = {"daily": 1, "weekly": 3, "monthly": 35, "quarterly": 100}
HORIZONS = {"4w": 4, "13w": 13}
EXTREME, COOLDOWN_W = 75.0, 8

# what each regime "should" predict; sign = expected direction of the target
# when stress is high (-1: target falls, +1: target rises)
TARGETS = {
    "tlt": ("TLT total return", "ret", -1),
    "us30y": ("30y UST yield (bp)", "diff_bp", +1),
    "c2s30s": ("2s30s curve (bp)", "diff_bp", +1),
    "spy": ("SPY total return", "ret", -1),
    "kbe_spy": ("Banks vs SPY (KBE-SPY)", "rel", -1),
    "kre_spy": ("Regional banks vs SPY (KRE-SPY)", "rel", -1),
    "hyg_ief": ("HY vs Treasuries (HYG-IEF)", "rel", -1),
    "vix": ("VIX (points)", "diff", +1),
    "gold": ("Gold (GLD)", "ret", +1),
    "usdjpy": ("USD/JPY", "ret", -1),
}
REGIME_TARGETS = {
    "sovereign_fiscal": ["tlt", "us30y", "c2s30s", "gold", "spy"],
    "liquidity_tightening": ["spy", "tlt", "usdjpy", "hyg_ief"],
    "funding_crisis": ["kbe_spy", "kre_spy", "spy", "vix"],
    "market_functioning": ["tlt", "vix", "spy", "c2s30s"],
    "credit_stress": ["hyg_ief", "spy", "kbe_spy", "vix"],
    "policy_intervention": ["spy", "tlt", "hyg_ief"],
    "overall": ["spy", "vix", "hyg_ief", "tlt"],
}


# ----------------------------------------------------------------- fetch
def _fetch_one(spec):
    try:
        s = spec["fetch"]()
        s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return spec["id"], (s if len(s) else None), None
    except Exception as exc:
        return spec["id"], None, f"{type(exc).__name__}: {str(exc)[:120]}"


def fetch_raw(refresh: bool):
    if CACHE.exists() and not refresh:
        return pickle.loads(CACHE.read_bytes())
    si.START = FETCH_START
    import yfinance as yf
    specs = [s for s in si.CATALOG if not s.get("stub")]
    with ThreadPoolExecutor(max_workers=si.MAX_WORKERS) as ex:
        res = list(ex.map(_fetch_one, specs))
    raw = {i: s for i, s, _ in res if s is not None}
    errors = {i: e for i, _, e in res if e}
    px = yf.download(["TLT", "SPY", "KBE", "KRE", "HYG", "IEF", "GLD", "^VIX", "JPY=X"],
                     start=FETCH_START, progress=False, auto_adjust=True)["Close"]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    rates = pd.concat({k: fred_series(k, FETCH_START) for k in ("DGS2", "DGS30")}, axis=1)
    out = {"raw": raw, "errors": errors, "px": px, "rates": rates, "fetched_at": now_iso()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out


# ------------------------------------------------- point-in-time percentiles
def pit_frame(s: pd.Series, spec: dict, grid: pd.DatetimeIndex, regime: str) -> pd.DataFrame:
    """Per-Friday (pct, zone, stale, first_use) using only data published by then."""
    lag = pd.Timedelta(days=RELEASE_LAG.get(spec["frequency"], 3))
    avail = s.index + lag                       # date each obs becomes known
    vals = s.values
    direction = spec["direction"]
    if regime == "policy_intervention" and spec["id"] == "fed_bs_13w":
        direction = 1
    binary = spec.get("binary")
    stale_days = si.STALE_DAYS.get(spec["frequency"], 30)
    rows = []
    for d in grid:
        n = int(np.searchsorted(avail, d, side="right"))
        if n == 0:
            rows.append((np.nan, False, False, False)); continue
        t = s.index[n - 1]
        lo = int(np.searchsorted(s.index, t - pd.DateOffset(years=STATS_YEARS), side="right"))
        if (t - s.index[lo]).days < MIN_YEARS * 365:
            rows.append((np.nan, False, False, False)); continue
        w = vals[lo:n]
        v = w[-1]
        pct = ((w < v).mean() + 0.5 * (w == v).mean()) * 100
        dpct = pct if direction > 0 else 100 - pct
        lo3 = int(np.searchsorted(s.index, t - pd.DateOffset(years=Z_YEARS), side="right"))
        w3 = vals[lo3:n]
        z = (v - w3.mean()) / w3.std() * direction if len(w3) >= 12 and w3.std() > 0 else 0.0
        zone = dpct >= 90 or z >= 2
        fu = False
        if binary is not None:
            idx = s.index[:n]
            recent = vals[:n][idx > t - pd.Timedelta(days=30)]
            prior = vals[:n][(idx <= t - pd.Timedelta(days=30)) & (idx > t - pd.Timedelta(days=120))]
            active = v > binary
            fu = bool(len(recent) and recent.max() > binary and len(prior) and prior.max() <= binary)
            turn = spec["id"] == "srf_usage"     # turn_driven not reconstructable
            dpct = sr._facility_pct(dpct, {"active": active, "first_use": fu, "turn_driven": turn})
            zone = (zone and active) or (fu and not turn)
            fu = fu and not turn
        stale = (d - t).days > stale_days + lag.days
        rows.append((dpct, zone, stale, fu))
    return pd.DataFrame(rows, index=grid, columns=["pct", "zone", "stale", "fu"])


def build_history(raw: dict) -> pd.DataFrame:
    last = max(s.index[-1] for s in raw.values())
    grid = pd.date_range(GRID_START, last, freq="W-FRI")
    specs = {s["id"]: s for s in si.CATALOG if s["id"] in raw}
    cols = {}
    for rid in sr.STRESS_REGIMES:
        num = np.zeros(len(grid)); den = np.zeros(len(grid))
        nzone = np.zeros(len(grid)); nok = np.zeros(len(grid))
        fu_any = np.zeros(len(grid), bool)
        for iid, spec in specs.items():
            if rid not in spec["regimes"]:
                continue
            fr = pit_frame(raw[iid], spec, grid, rid)
            p = fr["pct"].values.astype(float)
            m = ~np.isnan(p)
            rec = {"group": spec["group"], "frequency": spec["frequency"],
                   "binary": "binary" in spec}
            for i in np.where(m)[0]:
                w = sr._member_weight({**rec, "stale": bool(fr["stale"].iat[i])}, rid,
                                      bool(fr["zone"].iat[i]))
                num[i] += p[i] * w; den[i] += w
            nzone += fr["zone"].values & m
            nok += m
            fu_any |= fr["fu"].values.astype(bool)
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(den > 0, num / den, np.nan)
        if rid == "policy_intervention":
            score = np.where(fu_any, np.fmax(score, sr.POLICY_FIRST_USE_FLOOR), score)
        cols[rid] = score
        cols[f"{rid}__breadth"] = np.where(nok > 0, nzone / np.maximum(nok, 1), np.nan)
        cols[f"{rid}__n"] = nok
        logger.info("history %s done", rid)
    df = pd.DataFrame(cols, index=grid)
    sc = df[list(sr.STRESS_REGIMES)]
    df["overall"] = 0.5 * sc.max(axis=1) + 0.5 * sc.mean(axis=1)
    return df


# ------------------------------------------------------------------ targets
def build_targets(px: pd.DataFrame, rates: pd.DataFrame, grid: pd.DatetimeIndex) -> dict:
    wk = px.resample("W-FRI").last().reindex(grid).ffill()
    rt = rates.resample("W-FRI").last().reindex(grid).ffill()
    lvl = {
        "tlt": wk["TLT"], "spy": wk["SPY"], "gold": wk["GLD"], "usdjpy": wk["JPY=X"],
        "vix": wk["^VIX"], "us30y": rt["DGS30"] * 100,
        "c2s30s": (rt["DGS30"] - rt["DGS2"]) * 100,
        "kbe_spy": (wk["KBE"], wk["SPY"]), "kre_spy": (wk["KRE"], wk["SPY"]),
        "hyg_ief": (wk["HYG"], wk["IEF"]),
    }
    out = {}
    for tid, (_, kind, _) in TARGETS.items():
        for hname, h in HORIZONS.items():
            x = lvl[tid]
            if kind == "ret":
                f = x.shift(-h) / x - 1
            elif kind == "rel":
                a, b = x
                f = (a.shift(-h) / a) - (b.shift(-h) / b)
            else:
                f = x.shift(-h) - x
            out[(tid, hname)] = f * (100 if kind in ("ret", "rel") else 1)
    return out


# -------------------------------------------------------------------- tests
def _spearman(a: pd.Series, b: pd.Series):
    m = a.notna() & b.notna()
    if m.sum() < 30:
        return None, int(m.sum())
    return float(a[m].rank().corr(b[m].rank())), int(m.sum())


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def evaluate(hist: pd.DataFrame, targets: dict) -> list[dict]:
    rows = []
    for rid, tids in REGIME_TARGETS.items():
        lvl = hist[rid]
        signals = {"level": lvl, "chg_4w": lvl.diff(4)}
        if f"{rid}__breadth" in hist:
            signals["breadth"] = hist[f"{rid}__breadth"]
        prev = lvl.shift(1)
        calm_before = (lvl.shift(1).rolling(COOLDOWN_W).max() < EXTREME)
        entries = (lvl >= EXTREME) & (prev < EXTREME) & calm_before
        for tid in tids:
            tlabel, _, exp_sign = TARGETS[tid]
            for hname, h in HORIZONS.items():
                fwd = targets[(tid, hname)]
                base = fwd.dropna()
                res = {"regime": rid, "target": tid, "target_label": tlabel,
                       "horizon": hname, "expected_sign": exp_sign,
                       "uncond_mean": _r(base.mean()), "signals": {}}
                for sname, sig in signals.items():
                    ic, n = _spearman(sig, fwd)
                    if ic is None:
                        continue
                    n_eff = n / h
                    t = ic * math.sqrt(max(n_eff - 2, 1)) / math.sqrt(max(1 - ic * ic, 1e-9))
                    m = sig.notna() & fwd.notna()
                    half = m[m].index[len(m[m]) // 2]
                    ic1, _ = _spearman(sig[:half], fwd[:half])
                    ic2, _ = _spearman(sig[half:], fwd[half:])
                    res["signals"][sname] = {
                        "ic": _r(ic), "t_eff": _r(t, 2), "n": n, "n_eff": int(n_eff),
                        "ic_first_half": _r(ic1), "ic_second_half": _r(ic2),
                        "stable": bool(ic1 is not None and ic2 is not None and np.sign(ic1) == np.sign(ic2)),
                        "right_way": bool(np.sign(ic) == exp_sign),
                    }
                buckets = []
                for name, lo, hi in sr.LEVELS:
                    m = (lvl >= lo) & (lvl < hi) & fwd.notna()
                    v = fwd[m]
                    buckets.append({"level": name, "weeks": int(m.sum()),
                                    "mean": _r(v.mean()) if len(v) else None,
                                    "median": _r(v.median()) if len(v) else None,
                                    "hit_expected": _r((np.sign(v) == exp_sign).mean()) if len(v) else None})
                res["buckets"] = buckets
                ev = fwd[entries & fwd.notna()]
                res["extreme_entries"] = {
                    "n": int(len(ev)), "dates": [d.strftime("%Y-%m-%d") for d in ev.index],
                    "mean": _r(ev.mean()) if len(ev) else None,
                    "hit_expected": _r((np.sign(ev) == exp_sign).mean()) if len(ev) else None,
                }
                rows.append(res)
    return rows


def verdicts(rows: list[dict]) -> dict:
    """One line per regime: does any signal predict its targets, the right way, stably?"""
    out = {}
    for rid in REGIME_TARGETS:
        good = []
        for r in rows:
            if r["regime"] != rid:
                continue
            for sname, s in r["signals"].items():
                if s["right_way"] and s["stable"] and abs(s["t_eff"] or 0) >= 2:
                    good.append(f"{sname} -> {r['target']} {r['horizon']} (IC {s['ic']:+.2f}, t {s['t_eff']:.1f})")
        out[rid] = {"evidence": good, "grade": "useful" if len(good) >= 2 else "weak" if good else "none"}
    return out


# --------------------------------------------------------------------- main
def run(refresh=False, publish=False):
    t0 = time.time()
    data = fetch_raw(refresh)
    hist = build_history(data["raw"])
    targets = build_targets(data["px"], data["rates"], hist.index)
    rows = evaluate(hist, targets)
    payload = {
        "generated_at": now_iso(), "data_fetched_at": data["fetched_at"],
        "runtime_s": round(time.time() - t0, 1),
        "grid": {"start": hist.index[0].strftime("%Y-%m-%d"),
                 "end": hist.index[-1].strftime("%Y-%m-%d"), "weeks": len(hist)},
        "fetch_errors": data["errors"],
        "coverage": {rid: {"first_week": (hist[rid].first_valid_index() or pd.NaT).strftime("%Y-%m-%d"),
                           "members_now": int(hist[f"{rid}__n"].iloc[-1]),
                           "members_2010": int(hist[f"{rid}__n"].asof(pd.Timestamp("2010-12-31")))}
                     for rid in sr.STRESS_REGIMES},
        "verdicts": verdicts(rows),
        "results": rows,
        "history": {"dates": [d.strftime("%Y-%m-%d") for d in hist.index],
                    **{k: [_r(v, 1) for v in hist[k]] for k in list(sr.STRESS_REGIMES) + ["overall"]}},
        "method": {
            "point_in_time": f"Weekly Fridays from {GRID_START}; each indicator uses only obs published "
                             f"by that Friday (lags {RELEASE_LAG}); percentile within trailing "
                             f"{STATS_YEARS}y of its own obs, >= {MIN_YEARS}y required.",
            "weights": "Same member weights, facility rules and policy floor as stress_regime; SRF "
                       "first use treated as turn-driven (not reconstructable).",
            "ic": "Spearman rank correlation of signal vs forward change; t_eff uses n_eff = n/horizon "
                  "to account for overlapping windows. 'right_way' = sign matches the expected "
                  "direction; 'stable' = same sign in both halves of the sample.",
            "grade": "useful = >= 2 (signal, target) pairs right-way, stable, |t_eff| >= 2; weak = 1; none = 0.",
            "caveats": "Membership shrinks going back (SOFR from 2018, many ECB/OFR series later), so "
                       "early scores rest on fewer indicators. Indicators are today's catalog, chosen "
                       "with hindsight. Releases lags are approximations; revised data is used as-is.",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, default=str, separators=(",", ":")))
    if publish:
        dump("backtest.json", payload)
    return payload


def report(p: dict) -> None:
    print(f"\nBacktest {p['grid']['start']} .. {p['grid']['end']} ({p['grid']['weeks']} weeks), "
          f"{p['runtime_s']}s")
    if p["fetch_errors"]:
        print("fetch errors:", ", ".join(p["fetch_errors"]))
    for rid, c in p["coverage"].items():
        print(f"  {rid:22} from {c['first_week']}  members 2010={c['members_2010']} now={c['members_now']}")
    for rid, v in p["verdicts"].items():
        print(f"\n== {rid}: {v['grade'].upper()}")
        for e in v["evidence"]:
            print("   +", e)
        for r in p["results"]:
            if r["regime"] != rid or r["horizon"] != "13w":
                continue
            sig = "  ".join(f"{k} IC {s['ic']:+.2f} t {s['t_eff']:+.1f}{'' if s['stable'] else ' (unstable)'}"
                            for k, s in r["signals"].items())
            b = " | ".join(f"{x['level'][:4]} {x['mean'] if x['mean'] is not None else '-':>6} (n{x['weeks']})"
                           for x in r["buckets"])
            e = r["extreme_entries"]
            print(f"   {r['target']:8} 13w  {sig}")
            print(f"            buckets: {b}   uncond {r['uncond_mean']}")
            if e["n"]:
                print(f"            extreme entries n={e['n']} mean {e['mean']} hit {e['hit_expected']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download raw series")
    ap.add_argument("--publish", action="store_true", help="also write site/data/stress/backtest.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report(run(a.refresh, a.publish))
