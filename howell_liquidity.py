"""Howell-style (Capital Wars) Global Liquidity module.  Spec: research/liquidity_audit.md §2, §4.

Stdlib only. Weekly Friday grid from 2003, every input point-in-time (used only from its release
date), daily nowcast for the latest point. Public functions: compute(), history(), calibrate().

What this is: a free-data PROXY of Howell's Global Liquidity. FED_LIQ reproduces his identity;
the GL proxy (CB liquidity in USD + UST collateral at market value, x MOVE multiplier) can only
hope to match his momentum / phase, not his $trn level. calibrate() measures how well it does.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import io
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import howell_mlib as mlib  # noqa: E402
from howell_mlib import Series, clip, corr, d2s, ema, fridays, log, mean, s2d, sd  # noqa: E402

TODAY = mlib.TODAY
START = dt.date(2003, 1, 3)
RULES_PATH = mlib.MODEL / "rules.json"
HOWELL_CSV = mlib.MODEL / "howell_published.csv"
CALIB_PATH = mlib.DATA / "liq_calibration.json"
HIST_PATH = mlib.DATA / "liq_history.json"

# ------------------------------------------------------------------ rules (ids + audit defaults)
DEFAULT_RULES = {
    "HW-FEDLIQ-DEF": {"formula": "WRESCRT-WTREGEN-WLRRAL-WCURCIR-RESPPLLOPNWW", "gap_alert_bn": 50},
    "HW-PHASE-DEF": {"ema_weeks": 4, "lookback_weeks": 13, "dead_band": 2.0, "persist_weeks": 4},
    "HW-GLI-NORM": {"mean": 50, "sd_pts": 20, "window_weeks": 520, "min_weeks": 260, "blend_g3": 0.5},
    "HW-MOVE-MULT": {"m0": 1.0, "per_point": 0.001, "neutral": 95, "avg_days": 63},
    "HW-DXY-SENS": {"pts_per_10pct": -5.0},
    "HW-MOVE-SENS": {"pts_per_10": -2.0},
    "HW-OIL-SENS": {"pts_per_10usd": -1.5},
    "HW-CYCLE-65M": {"period_months": 65, "trough": "2022-12-15"},
    "HW-UST-DURATION": {"duration_years": 6.0},
    "HW-RISK-SWITCH": {"on": ["Rebound", "Calm"], "off": ["Speculation", "Turbulence"]},
    "HW-RELEASE-LAGS": {"h41_days": 1, "ecb_days": 4, "boj_bdays": 2, "pboc_days": 15, "fx": "next Monday (H.10)"},
    "HW-STALE-10D": {"days_past_cadence": 10},
    "HW-CURVE-REGIME": {"lookback_weeks": 13},
}
_RULES_USED: dict[str, dict] = {}
_RULES_FILE = None


def _load_rules_file():
    global _RULES_FILE
    if _RULES_FILE is None:
        _RULES_FILE = {}
        try:
            j = json.loads(RULES_PATH.read_text())
            items = j.get("rules", j) if isinstance(j, dict) else j
            if isinstance(items, dict):
                for k, v in items.items():
                    _RULES_FILE[k] = v if isinstance(v, dict) else {"value": v}
            elif isinstance(items, list):
                for v in items:
                    if isinstance(v, dict) and v.get("id"):
                        _RULES_FILE[v["id"]] = v
        except Exception:  # noqa: BLE001  (missing or being written)
            pass
    return _RULES_FILE


def rule(rid: str) -> dict:
    """Params for a rule id: from model/rules.json if it carries matching keys, else audit defaults."""
    p = dict(DEFAULT_RULES.get(rid, {}))
    src = "audit-default"
    r = _load_rules_file().get(rid)
    if r:
        cand = r.get("params") if isinstance(r.get("params"), dict) else r
        hit = {k: cand[k] for k in p if k in cand and isinstance(cand[k], (int, float, str, list)) and not isinstance(cand[k], bool)}
        if hit:
            p.update(hit)
            src = "rules.json"
        else:
            src = "rules.json(id present, no matching params; audit defaults)"
    _RULES_USED[rid] = {"source": src, "params": p}
    return p


# ------------------------------------------------------------------ inputs / freshness
INPUTS: dict[str, dict] = {}


def _next_monday(d):
    return d + dt.timedelta(days=7 - d.weekday())


def _month_end(d):
    nm = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return nm - dt.timedelta(days=1)


def _register(name, s: Series, source, cadence_days, lag_desc, file_key=None, unit=""):
    stale_days = rule("HW-STALE-10D")["days_past_cadence"]
    if s is None or not len(s):
        INPUTS[name] = {"value": None, "as_of": None, "release_lag": lag_desc, "source": source, "stale": True,
                        "error": "no data"}
        return
    ref, val = s.last()
    if cadence_days >= 28:  # monthly series dated at month start -> reference is month end
        ref_end = _month_end(ref) if ref.day == 1 else ref
    else:
        ref_end = ref
    lag_days = (s.avail[-1] - s.ref[-1]).days
    age = (TODAY - ref_end).days
    st = mlib.SOURCES.get(file_key or "", {})
    stale = age > cadence_days + max(lag_days, 0) + stale_days or bool(st.get("stale"))
    INPUTS[name] = {"value": round(val, 4), "unit": unit, "as_of": d2s(ref), "release_lag": lag_desc,
                    "source": source, "stale": stale, "age_days": age,
                    "cache_fallback": bool(st.get("stale")), "fetched": st.get("fetched")}


# ------------------------------------------------------------------ data loaders
FRED_SPECS = {
    # id: (max_age_h, avail-fn or lag days, cadence days, desc)
    "WRESCRT": (20, 1, 7, "H.4.1 Thu (Wed ref +1d)"),
    "WTREGEN": (20, 1, 7, "H.4.1 +1d"),
    "WLRRAL": (20, 1, 7, "H.4.1 +1d"),
    "WCURCIR": (20, 1, 7, "H.4.1 +1d"),
    "RESPPLLOPNWW": (20, 1, 7, "H.4.1 +1d"),
    "WRESBAL": (20, 1, 7, "H.4.1 +1d"),
    "WALCL": (20, 1, 7, "H.4.1 +1d"),
    "WDTGAL": (20, 1, 7, "H.4.1 +1d"),
    "RRPONTSYD": (12, 0, 1, "same day"),
    "RPONTSYD": (12, 0, 1, "same day"),
    "DEXUSEU": (12, "mon", 1, "H.10 next Monday"),
    "DEXJPUS": (12, "mon", 1, "H.10 next Monday"),
    "DEXCHUS": (12, "mon", 1, "H.10 next Monday"),
    "DEXUSUK": (12, "mon", 1, "H.10 next Monday"),
    "DTWEXBGS": (12, "mon", 1, "H.10 next Monday"),
    "DGS10": (12, 1, 1, "+1d"),
    "DGS2": (12, 1, 1, "+1d"),
    "DCOILWTICO": (12, 2, 1, "+2d"),
    "ECBASSETSW": (20, 4, 7, "ECB +4d"),
    "JPNASSETS": (72, "boj", 31, "month-end +2 bdays"),
    "FYGFDPUN": (72, "q70", 92, "quarter-end +70d"),
}


def _avail_fn(spec):
    if spec == "mon":
        return _next_monday
    if spec == "boj":
        return lambda d: mlib.add_bdays(_month_end(d), rule("HW-RELEASE-LAGS")["boj_bdays"])
    if spec == "q70":
        return lambda d: _month_end(d.replace(month=min(12, d.month + 2))) + dt.timedelta(days=70)
    return None


def _fred_one(sid):
    max_age, lag, cad, desc = FRED_SPECS[sid]
    av = _avail_fn(lag) if isinstance(lag, str) else None
    try:
        s = mlib.fred(sid, max_age_h=max_age, lag_days=lag if isinstance(lag, int) else 0, avail=av, start="1999-01-01")
    except Exception as e:  # noqa: BLE001
        log(f"liquidity: FRED {sid} failed: {e}")
        s = Series([], name=sid)
    _register(sid, s, f"FRED {sid}", cad, desc, file_key=f"fred_{sid}.csv")
    return sid, s


def _ecb_ilm():
    """Eurosystem monetary base, weekly (EUR mn): banknotes + current accounts + deposit facility."""
    keys = {"banknotes": "W.U2.C.L010000.Z5.EUR", "current_accounts": "W.U2.C.L020100.U2.EUR",
            "deposit_facility": "W.U2.C.L020200.U2.EUR"}
    parts = {}
    for nm, k in keys.items():
        url = f"https://data-api.ecb.europa.eu/service/data/ILM/{k}?format=csvdata&startPeriod=2001-01-01"
        b = mlib.cached(f"ecb_ilm_{nm}.csv", url, 20, timeout=60,
                        validate=lambda b: None if b.startswith(b"KEY") else (_ for _ in ()).throw(ValueError("not csv")))
        d = {}
        for row in csv.DictReader(io.StringIO(b.decode("utf8", "replace"))):
            try:
                y, w = row["TIME_PERIOD"].split("-W")
                d[dt.date.fromisocalendar(int(y), int(w), 5)] = float(row["OBS_VALUE"])
            except Exception:  # noqa: BLE001
                pass
        parts[nm] = d
    dates = sorted(set.intersection(*(set(v) for v in parts.values())))
    lag = rule("HW-RELEASE-LAGS")["ecb_days"]
    s = Series([(d, sum(parts[n][d] for n in parts)) for d in dates], lag_days=lag, name="ECB_MB")
    stale_src = any(mlib.SOURCES.get(f"ecb_ilm_{n}.csv", {}).get("stale") for n in keys)
    mlib.SOURCES["ecb_ilm"] = {"stale": stale_src}
    _register("ECB_MB", s, "ECB Data Portal ILM (banknotes+CA+DF)", 7, f"Fri ref +{lag}d", file_key="ecb_ilm", unit="EUR mn")
    return s


def _pboc_reserve_money():
    url = "https://api.db.nomics.world/v22/series/IMF/IFS/M.CN.14____XDC?observations=1"
    b = mlib.cached("dbn_imf_ifs_cn_reserve_money.json", url, 72, timeout=60)
    doc = json.loads(b)["series"]["docs"][0]
    lag = rule("HW-RELEASE-LAGS")["pboc_days"]
    pairs = []
    for p, v in zip(doc["period"], doc["value"]):
        try:
            y, m = p.split("-")
            pairs.append((dt.date(int(y), int(m), 1), float(v)))
        except Exception:  # noqa: BLE001
            pass
    s = Series(pairs, avail=lambda d: _month_end(d) + dt.timedelta(days=lag), name="PBOC_RM")
    _register("PBOC_RM", s, "DBnomics IMF/IFS M.CN.14____XDC (reserve money)", 31, f"month-end +{lag}d",
              file_key="dbn_imf_ifs_cn_reserve_money.json", unit="CNY mn")
    return s


def _boe_reserve_money():
    """BoE monetary base (notes + reserve balances) via DBnomics IMF/IFS M.GB.14____XDC, GBP mn.
    The BoE's own IADB endpoint has no confirmed weekly reserve-balance code; IFS is monthly and
    currently ends mid-2025, so this leg is flagged stale (held flat, FX re-marked daily)."""
    url = "https://api.db.nomics.world/v22/series/IMF/IFS/M.GB.14____XDC?observations=1"
    b = mlib.cached("dbn_imf_ifs_gb_reserve_money.json", url, 72, timeout=60)
    doc = json.loads(b)["series"]["docs"][0]
    lag = rule("HW-RELEASE-LAGS")["pboc_days"]
    pairs = []
    for p, v in zip(doc["period"], doc["value"]):
        try:
            y, m = p.split("-")
            pairs.append((dt.date(int(y), int(m), 1), float(v)))
        except Exception:  # noqa: BLE001
            pass
    s = Series(pairs, avail=lambda d: _month_end(d) + dt.timedelta(days=lag), name="BOE_RM")
    _register("BOE_RM", s, "DBnomics IMF/IFS M.GB.14____XDC (reserve money)", 31, f"month-end +{lag}d",
              file_key="dbn_imf_ifs_gb_reserve_money.json", unit="GBP mn")
    return s


def _debt_to_penny():
    url = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/debt_to_penny"
           "?fields=record_date,debt_held_public_amt&filter=record_date:gte:2003-01-01&page[size]=10000")
    b = mlib.cached("fiscal_debt_to_penny.json", url, 12, timeout=60)
    pairs = []
    for r in json.loads(b)["data"]:
        try:
            pairs.append((s2d(r["record_date"]), float(r["debt_held_public_amt"]) / 1e9))
        except (TypeError, ValueError):
            pass
    s = Series(pairs, lag_days=1, name="DTP")
    _register("DEBT_HELD_PUBLIC", s, "FiscalData Debt to the Penny debt_held_public_amt", 1, "+1d",
              file_key="fiscal_debt_to_penny.json", unit="USD bn")
    return s


def _dts_tga(since: dt.date):
    url = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance"
           f"?filter=record_date:gte:{d2s(since)}&page[size]=100")
    b = mlib.cached("fiscal_dts_tga.json", url, 6, timeout=40)
    pairs = []
    for r in json.loads(b)["data"]:
        if r.get("account_type") == "Treasury General Account (TGA) Closing Balance":
            v = r.get("close_today_bal")
            if v in (None, "", "null"):
                v = r.get("open_today_bal")  # DTS puts the closing balance in this column for that row
            try:
                pairs.append((s2d(r["record_date"]), float(v) / 1000))
            except (TypeError, ValueError):
                pass
    s = Series(pairs, lag_days=1, name="DTS_TGA")
    _register("DTS_TGA", s, "FiscalData DTS TGA closing balance", 1, "+1d (DTS 4pm next day)",
              file_key="fiscal_dts_tga.json", unit="USD bn")
    return s


def _move():
    try:
        s = mlib.yahoo("^MOVE", max_age_h=12, start="2002-01-01")
        _register("MOVE", s, "Yahoo ^MOVE", 1, "same day", file_key="yahoo_MOVE.json")
        if len(s) > 100:
            return s, "yahoo ^MOVE"
    except Exception as e:  # noqa: BLE001
        log(f"liquidity: MOVE failed ({e}); using realised DGS10 vol")
    return None, "fallback realised 10y vol"


# ------------------------------------------------------------------ core build (memoised)
_CORE = None


def _load_all():
    t0 = time.time()
    S = {}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(_fred_one, sid) for sid in FRED_SPECS]
        f_ecb = ex.submit(_safe, _ecb_ilm)
        f_pb = ex.submit(_safe, _pboc_reserve_money)
        f_boe = ex.submit(_safe, _boe_reserve_money)
        f_dtp = ex.submit(_safe, _debt_to_penny)
        f_mv = ex.submit(_safe, _move)
        for f in futs:
            sid, s = f.result()
            S[sid] = s
        S["ECB_MB"] = f_ecb.result()
        S["PBOC_RM"] = f_pb.result()
        S["BOE_RM"] = f_boe.result()
        S["DTP"] = f_dtp.result()
        mv = f_mv.result()
        S["MOVE"], S["_move_src"] = mv if mv else (None, "fallback realised 10y vol")
    log(f"liquidity: inputs loaded in {time.time() - t0:.1f}s")
    return S


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log(f"liquidity: {fn.__name__} failed: {e}")
        return None


def _fed_liq_series(S):
    """FED_LIQ on H.4.1 Wednesdays ($bn), avail Thursday. Week-average components as in the audit
    (WRESCRT/WTREGEN/WCURCIR are week averages; FRED has no Wednesday-level Reserve Bank Credit),
    WLRRAL and RESPPLLOPNWW are Wednesday levels. Check is against WRESBAL (week average)."""
    rule("HW-FEDLIQ-DEF")
    rc = S["WRESCRT"]
    out, street, core = [], [], []
    for d, v in zip(rc.ref, rc.val):
        tga, rrp, cur = S["WTREGEN"].at_ref(d), S["WLRRAL"].at_ref(d), S["WCURCIR"].at_ref(d)
        if None in (tga, rrp, cur):
            continue
        losses = S["RESPPLLOPNWW"].at_ref(d) or 0.0
        out.append((d, (v - tga - rrp - cur - losses) / 1000))
        core.append((d, (v - tga - rrp - cur) / 1000))
    for d, v in zip(S["WALCL"].ref, S["WALCL"].val):
        tga = S["WDTGAL"].at_ref(d)
        on = S["RRPONTSYD"].at_ref(d) or 0.0
        if tga is not None:
            street.append((d, (v - tga) / 1000 - on))
    lag = rule("HW-RELEASE-LAGS")["h41_days"]
    global _FED_CORE
    _FED_CORE = Series(core, lag_days=lag, name="FED_LIQ_CORE")
    return Series(out, lag_days=lag, name="FED_LIQ"), Series(street, lag_days=lag, name="NET_LIQ_STREET")


_FED_CORE = None


def _nowcast(S, fed: Series):
    """Last H.4.1 FED_LIQ minus ΔTGA (DTS) minus ΔON-RRP plus ΔSRF/repo since that Wednesday."""
    wref, wval = fed.last()
    notes = []
    if wref is None:
        return None, None, ["no FED_LIQ"]
    tga = _safe(lambda: _dts_tga(wref - dt.timedelta(days=7)))
    now_v, now_d = wval, wref
    if tga is not None and len(tga) and tga.last()[0] > wref and tga.at_ref(wref) is not None:
        d_tga = tga.last()[1] - tga.at_ref(wref)
        now_d = tga.last()[0]
        now_v -= d_tga
        notes.append(f"ΔTGA(DTS) {d_tga:+.1f}bn")
    else:
        notes.append("DTS TGA unavailable or not newer than H.4.1: TGA held at weekly value")
    for sid, sign in (("RRPONTSYD", -1), ("RPONTSYD", +1)):
        s = S.get(sid)
        if s is not None and len(s) and s.last()[0] > wref:
            base = s.at_ref(wref) or 0.0
            dv = s.last()[1] - base
            now_v += sign * dv
            now_d = max(now_d, s.last()[0])
            notes.append(f"Δ{sid} {dv:+.1f}bn (sign {sign:+d})")
    return now_v, now_d, notes


def _fx_2019(s: Series):
    return mean([v for d, v in zip(s.ref, s.val) if d.year == 2019])


def _gli_transform(L, blend_g3, cfg):
    """L: list of levels on the weekly grid (None allowed). Returns gli, g3, g12 lists."""
    n = len(L)
    lnL = [math.log(x) if x and x > 0 else None for x in L]
    g3 = [None] * n
    g12 = [None] * n
    for i in range(n):
        if lnL[i] is None:
            continue
        if i >= 13 and lnL[i - 13] is not None:
            g3[i] = 4.33 * (lnL[i] - lnL[i - 13])
        if i >= 52 and lnL[i - 52] is not None:
            g12[i] = lnL[i] - lnL[i - 52]
    b = [None if (x is None or y is None) else blend_g3 * x + (1 - blend_g3) * y for x, y in zip(g3, g12)]
    W, MIN = int(cfg["window_weeks"]), int(cfg["min_weeks"])
    gli = [None] * n
    for i in range(n):
        if b[i] is None:
            continue
        win = [x for x in b[max(0, i - W + 1):i + 1] if x is not None]
        if len(win) < MIN:
            continue
        m, s_ = mean(win), sd(win)
        if not s_:
            continue
        gli[i] = clip(cfg["mean"] + cfg["sd_pts"] * (b[i] - m) / s_, 0, 100)
    return gli, g3, g12


def _phases(gli, dead_band, cfg):
    """Returns gli_s, d13, phase list (with persistence)."""
    k, lb, persist = int(cfg["ema_weeks"]), int(cfg["lookback_weeks"]), int(cfg["persist_weeks"])
    first = next((i for i, x in enumerate(gli) if x is not None), len(gli))
    gs = [None] * first + ema(gli[first:], k)
    n = len(gli)
    d13 = [None] * n
    for i in range(n):
        if i >= lb and gs[i] is not None and gs[i - lb] is not None and i - lb >= first:
            d13[i] = gs[i] - gs[i - lb]
    phase = [None] * n
    cur, cand, run, direction = None, None, 0, None
    for i in range(n):
        if d13[i] is None:
            continue
        if d13[i] > dead_band:
            direction = 1
        elif d13[i] < -dead_band:
            direction = -1
        if direction is None:
            continue
        hi = gs[i] >= 50
        c = ("Calm" if direction > 0 else "Speculation") if hi else ("Rebound" if direction > 0 else "Turbulence")
        if cur is None:
            cur = c
        if c == cand:
            run += 1
        else:
            cand, run = c, 1
        if cand != cur and run >= persist:
            cur = cand
        phase[i] = cur
    return gs, d13, phase


def _core():
    global _CORE
    if _CORE is not None:
        return _CORE
    S = _load_all()
    fed, street = _fed_liq_series(S)
    now_v, now_d, now_notes = _nowcast(S, fed)

    grid = fridays(START, TODAY)
    if grid[-1] != TODAY:
        grid.append(TODAY)  # daily nowcast point
    n = len(grid)

    fx = {k: S[k] for k in ("DEXUSEU", "DEXJPUS", "DEXCHUS", "DEXUSUK")}
    fx19 = {k: _fx_2019(v) for k, v in fx.items()}

    # ---- legs: (name, series, local->bn factor, to_usd(local_bn, fxdict), kind, source)
    legs = []
    if S["ECB_MB"] is not None and len(S["ECB_MB"]) > 500:
        legs.append(("ECB", S["ECB_MB"], 1e-3, lambda x, f: x * f["DEXUSEU"], "net",
                     "ECB ILM banknotes+current accounts+deposit facility"))
    else:
        legs.append(("ECB", S["ECBASSETSW"], 1e-3, lambda x, f: x * f["DEXUSEU"], "gross", "FRED ECBASSETSW (gross)"))
    legs.append(("BoJ", S["JPNASSETS"], 0.1, lambda x, f: x / f["DEXJPUS"], "gross", "FRED JPNASSETS (gross total assets)"))
    if S["PBOC_RM"] is not None and len(S["PBOC_RM"]):
        legs.append(("PBoC", S["PBOC_RM"], 1e-3, lambda x, f: x / f["DEXCHUS"], "net",
                     "DBnomics IMF/IFS reserve money"))
    if S.get("BOE_RM") is not None and len(S["BOE_RM"]):
        legs.append(("BoE", S["BOE_RM"], 1e-3, lambda x, f: x * f["DEXUSUK"], "net",
                     "DBnomics IMF/IFS reserve money (GBP)"))

    leg_stale = {"ECB": INPUTS.get("ECB_MB" if legs[0][4] == "net" else "ECBASSETSW", {}).get("stale", True),
                 "BoJ": INPUTS.get("JPNASSETS", {}).get("stale", True),
                 "PBoC": INPUTS.get("PBOC_RM", {}).get("stale", True),
                 "BoE": INPUTS.get("BOE_RM", {}).get("stale", True)}

    # MOVE (or realised vol fallback) daily series
    mv = S["MOVE"]
    if mv is None:
        d10 = S["DGS10"]
        pairs = []
        for i in range(21, len(d10.val)):
            ch = [(d10.val[j] - d10.val[j - 1]) * 100 for j in range(i - 20, i + 1)]
            pairs.append((d10.ref[i], sd(ch) * math.sqrt(252)))
        mv = Series(pairs, lag_days=1, name="RV10")
        _register("MOVE", mv, "realised 21d DGS10 vol (bp, annualised) - MOVE fallback", 1, "+1d")
    mcfg = rule("HW-MOVE-MULT")
    dur = rule("HW-UST-DURATION")["duration_years"]
    y_ref = _fx_2019(S["DGS10"])

    fed_w, street_w, cb, cfx, ust, smb, gl, movea, mult = ([None] * n for _ in range(9))
    leg_usd = {lg[0]: [None] * n for lg in legs}
    for i, d in enumerate(grid):
        f = fed.asof(d)
        if i == n - 1 and now_v is not None:
            f = now_v
        fed_w[i] = f
        street_w[i] = street.asof(d)
        fxd = {k: v.asof(d) for k, v in fx.items()}
        tot, tot_c, ok = f, f, f is not None
        for name, s, fac, conv, kind, src in legs:
            if not ok or s is None:
                ok = False
                break
            loc = s.asof(d)
            if loc is None or fxd.get("DEXUSEU") is None or None in fxd.values():
                ok = False
                break
            u = conv(loc * fac, fxd)
            leg_usd[name][i] = u
            tot += u
            tot_c += conv(loc * fac, fx19)
        if ok:
            cb[i], cfx[i] = tot, tot_c
        dp = S["DTP"].asof(d) if S["DTP"] is not None else None
        if dp is None and S["FYGFDPUN"] is not None:
            q = S["FYGFDPUN"].asof(d)
            dp = q / 1000 if q else None
        y = S["DGS10"].asof(d)
        if dp is not None and y is not None:
            ust[i] = dp * math.exp(-dur * (y - y_ref) / 100)
        # MOVE 63d average of values available by d
        j = __import__("bisect").bisect_right(mv.avail, d)
        w = mv.val[max(0, j - int(mcfg["avg_days"])):j]
        if w:
            movea[i] = mean(w)
            mult[i] = mcfg["m0"] - mcfg["per_point"] * (movea[i] - mcfg["neutral"])
        if cb[i] is not None and ust[i] is not None:
            smb[i] = cb[i] + ust[i]
            if mult[i] is not None:
                gl[i] = smb[i] * mult[i]
    _CORE = dict(S=S, fed=fed, street=street, grid=grid, fed_w=fed_w, street_w=street_w, cb=cb, cfx=cfx,
                 ust=ust, smb=smb, gl=gl, movea=movea, mult=mult, mv=mv, legs=legs, leg_usd=leg_usd,
                 leg_stale=leg_stale, fx19=fx19, now=(now_v, now_d, now_notes), y_ref=y_ref)
    return _CORE


def _series_gli(C, blend):
    cfg = rule("HW-GLI-NORM")
    out = {}
    for k, key in (("headline", "gl"), ("fed", "fed_w"), ("cb", "cb"), ("smb", "smb")):
        out[k] = _gli_transform(C[key], blend, cfg)
    return out


# ------------------------------------------------------------------ calibration
AUDIT_PHASES = [("2023-03-01", "2023-12-31", "Rebound"), ("2024-01-01", "2024-12-31", "Calm"),
                ("2025-07-01", "2026-02-28", "Speculation"), ("2026-04-01", "2026-12-18", "Turbulence")]
AUDIT_GLI = [("2023-07-31", 16.5), ("2026-07-15", 40.0)]
AUDIT_LEVELS = [("2022-10-14", 158.0), ("2024-09-13", 176.0), ("2026-04-17", 190.0), ("2026-11-24", 196.6)]
AUDIT_GROWTH = [("2026-12-15", 5.1, 1.5)]
AUDIT_PEAK, AUDIT_TROUGH = "2025-09-30", "2022-12-15"


def _load_howell():
    rows = []
    try:
        with open(HOWELL_CSV, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    r["_d"] = s2d((r.get("date") or "").strip())
                except ValueError:
                    continue
                rows.append(r)
    except Exception:  # noqa: BLE001
        return []
    return rows


def _num(x):
    try:
        return float(str(x).replace("%", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None


def _dir(x):
    t = (x or "").strip().lower()
    if t in ("1", "+1", "-1", "0", "1.0", "-1.0"):
        return int(float(t)) or None
    t = (x or "").lower()
    if any(w in t for w in ("ris", "up", "expand", "improv", "accel", "increas", "rebound", "bottom")):
        return 1
    if any(w in t for w in ("fall", "down", "contract", "slow", "declin", "decel", "weak", "peak", "flat")):
        return -1 if "flat" not in t else 0
    return None


def _norm_phase(x):
    t = (x or "").lower()
    for p in ("Rebound", "Calm", "Speculation", "Turbulence"):
        if p.lower() in t:
            return p
    return None


def _idx(grid, d):
    i = __import__("bisect").bisect_right(grid, d) - 1
    return i if i >= 0 else None


def _metrics(C, gli, phase, gs, d13, rows, lo, hi):
    grid = C["grid"]
    gl = C["gl"]
    lo, hi = s2d(lo), s2d(hi)
    m = {}
    # phases: csv rows with a phase, plus audit period anchors sampled monthly
    pts = [(r["_d"], _norm_phase(r.get("phase"))) for r in rows if _norm_phase(r.get("phase"))]
    for a, b, p in AUDIT_PHASES:
        d = s2d(a)
        while d <= s2d(b):
            pts.append((d, p))
            d = (d.replace(day=1) + dt.timedelta(days=32)).replace(day=15)
    pts = [(d, p) for d, p in pts if lo <= d <= hi]
    hits = [(phase[_idx(grid, d)] == p) for d, p in pts if _idx(grid, d) is not None and phase[_idx(grid, d)]]
    m["phase_agree_pct"] = round(100 * sum(hits) / len(hits), 1) if hits else None
    m["phase_n"] = len(hits)
    # GLI points
    gp = [(r["_d"], _num(r.get("gli_index"))) for r in rows if _num(r.get("gli_index")) is not None]
    gp += [(s2d(d), v) for d, v in AUDIT_GLI]
    gp = [(d, v) for d, v in gp if lo <= d <= hi and _idx(grid, d) is not None]
    a = [gli[_idx(grid, d)] for d, _ in gp]
    m["gli_corr"] = _r(corr(a, [v for _, v in gp]))
    m["gli_mae"] = _r(mean([abs(x - v) for x, (_, v) in zip(a, gp) if x is not None]))
    m["gli_points"] = [{"date": d2s(d), "howell": v, "ours": _r(x)} for (d, v), x in zip(gp, a)][-8:]
    # direction sign agreement
    dp = [(r["_d"], _dir(r.get("direction"))) for r in rows if _dir(r.get("direction"))]
    dp = [(d, s) for d, s in dp if lo <= d <= hi and _idx(grid, d) is not None and d13[_idx(grid, d)] is not None]
    ag = [(1 if d13[_idx(grid, d)] > 0 else -1) == s for d, s in dp]
    m["direction_agree_pct"] = round(100 * sum(ag) / len(ag), 1) if ag else None
    m["direction_n"] = len(ag)
    # YoY
    yp = [(r["_d"], _num(r.get("yoy_pct"))) for r in rows if _num(r.get("yoy_pct")) is not None]
    yp += [(s2d(d), y) for d, y, _ in AUDIT_GROWTH]
    yp = [(d, y) for d, y in yp if lo <= d <= hi and _idx(grid, d) is not None]
    ours = []
    for d, _ in yp:
        i = _idx(grid, d)
        ours.append(100 * (gl[i] / gl[i - 52] - 1) if i >= 52 and gl[i] and gl[i - 52] else None)
    m["yoy_corr"] = _r(corr(ours, [y for _, y in yp]))
    m["yoy_n"] = len(yp)
    m["yoy_last"] = {"date": d2s(yp[-1][0]), "howell": yp[-1][1], "ours": _r(ours[-1])} if yp else None
    # 3m annualised growth
    gp3 = [(r["_d"], _num(r.get("g3m_ann_pct"))) for r in rows if _num(r.get("g3m_ann_pct")) is not None]
    gp3 += [(s2d(d), g) for d, _, g in AUDIT_GROWTH]
    gp3 = [(d, g) for d, g in gp3 if lo <= d <= hi and _idx(grid, d) is not None]
    o3 = []
    for d, _ in gp3:
        i = _idx(grid, d)
        o3.append(100 * 4.33 * math.log(gl[i] / gl[i - 13]) if i >= 13 and gl[i] and gl[i - 13] else None)
    m["g3_corr"] = _r(corr(o3, [g for _, g in gp3]))
    m["g3_n"] = len(gp3)
    return m


def _r(x, k=3):
    return None if x is None else round(x, k)


def _turning(C, gs):
    grid = C["grid"]

    def ext(a, b, fn):
        cand = [(gs[i], grid[i]) for i in range(len(grid)) if s2d(a) <= grid[i] <= s2d(b) and gs[i] is not None]
        return fn(cand)[1] if cand else None
    pk = ext("2024-07-01", "2026-06-30", max)
    tr = ext("2022-01-01", "2023-12-31", min)
    return {"our_peak": d2s(pk) if pk else None, "howell_peak": AUDIT_PEAK,
            "peak_err_weeks": round((pk - s2d(AUDIT_PEAK)).days / 7, 1) if pk else None,
            "our_trough": d2s(tr) if tr else None, "howell_trough": AUDIT_TROUGH,
            "trough_err_weeks": round((tr - s2d(AUDIT_TROUGH)).days / 7, 1) if tr else None,
            "note": "Howell: cycle trough Dec 2022 (GL level trough Oct 2022), underlying peak end-Q3 2025"}


def calibrate() -> dict:
    C = _core()
    rows = _load_howell()
    pcfg = rule("HW-PHASE-DEF")
    grid_res = []
    for blend in (0.0, 0.25, 0.5, 0.75):
        g = _gli_transform(C["gl"], blend, rule("HW-GLI-NORM"))[0]
        for band in (1.0, 2.0, 4.0):
            gs, d13, ph = _phases(g, band, pcfg)
            ins = _metrics(C, g, ph, gs, d13, rows, "2023-01-01", "2025-12-31")
            score = (ins["phase_agree_pct"] or 0) / 100 + 0.5 * (ins["gli_corr"] or 0) \
                + 0.5 * ((ins["direction_agree_pct"] or 50) - 50) / 50 + 0.5 * (ins["g3_corr"] or 0)
            grid_res.append({"blend_g3": blend, "dead_band": band, "score": round(score, 3),
                             "in_sample": ins, "_g": g, "_p": (gs, d13, ph)})
    best = max(grid_res, key=lambda x: x["score"])
    g = best["_g"]
    gs, d13, ph = best["_p"]
    oos = _metrics(C, g, ph, gs, d13, rows, "2026-01-01", "2026-12-31")
    # level growth between Howell's USD anchors vs ours (direction/turning points, not levels)
    lv = []
    for (a, va), (b, vb) in zip(AUDIT_LEVELS, AUDIT_LEVELS[1:]):
        ia, ib = _idx(C["grid"], s2d(a)), _idx(C["grid"], s2d(b))
        o = 100 * (C["gl"][ib] / C["gl"][ia] - 1) if C["gl"][ia] and C["gl"][ib] else None
        lv.append({"from": a, "to": b, "howell_pct": round(100 * (vb / va - 1), 1), "ours_pct": _r(o, 1)})
    res = {
        "computed": dt.datetime.now().isoformat(timespec="minutes"),
        "targets": {"howell_published_csv": HOWELL_CSV.exists(), "csv_rows": len(rows),
                    "audit_anchors": True},
        "chosen": {"blend_g3": best["blend_g3"], "dead_band": best["dead_band"],
                   "selection": "max(phase_agree + 0.5*gli_corr + 0.5*dir_edge + 0.5*g3_corr) on 2023-2025, 12-combo grid"},
        "in_sample_2023_2025": best["in_sample"],
        "out_of_sample_2026": oos,
        "turning_points": _turning(C, gs),
        "level_growth_vs_howell": lv,
        "grid": [{k: v for k, v in x.items() if not k.startswith("_") and k != "in_sample"}
                 | {"phase_agree": x["in_sample"]["phase_agree_pct"], "gli_corr": x["in_sample"]["gli_corr"]}
                 for x in grid_res],
        "caveats": ["Few published GLI points (audit: 2); phase anchors are period labels sampled monthly, so "
                    "agreement is autocorrelated and overstates independent evidence.",
                    "FRED returns latest-revised data, not vintages: point-in-time is by release date only."],
    }
    mlib.write_json(CALIB_PATH, res)
    return res


def _params():
    """Calibrated blend/dead band if a calibration <8 days old exists, else audit defaults."""
    try:
        j = json.loads(CALIB_PATH.read_text())
        if (dt.datetime.now() - dt.datetime.fromisoformat(j["computed"])).days < 8:
            return j["chosen"]["blend_g3"], j["chosen"]["dead_band"], "liq_calibration.json", j
    except Exception:  # noqa: BLE001
        pass
    try:
        j = calibrate()
        return j["chosen"]["blend_g3"], j["chosen"]["dead_band"], "calibrate() this run", j
    except Exception as e:  # noqa: BLE001
        log(f"liquidity: calibrate failed {e}")
        return rule("HW-GLI-NORM")["blend_g3"], rule("HW-PHASE-DEF")["dead_band"], "audit default", None


# ------------------------------------------------------------------ outputs
def _all():
    C = _core()
    blend, band, psrc, cal = _params()
    G = _series_gli(C, blend)
    gs, d13, ph = _phases(G["headline"][0], band, rule("HW-PHASE-DEF"))
    return C, blend, band, psrc, cal, G, gs, d13, ph


def history() -> list[dict]:
    C, blend, band, psrc, cal, G, gs, d13, ph = _all()
    rs = rule("HW-RISK-SWITCH")
    rows = []
    for i, d in enumerate(C["grid"]):
        if d.year < 2005:
            continue
        rows.append({"date": d2s(d), "gli": _r(G["headline"][0][i], 2), "gli_fed": _r(G["fed"][0][i], 2),
                     "gli_cb": _r(G["cb"][0][i], 2), "gli_smb": _r(G["smb"][0][i], 2), "gli_s": _r(gs[i], 2),
                     "phase": ph[i], "fed_liq_bn": _r(C["fed_w"][i], 1), "gl_proxy_bn": _r(C["gl"][i], 0),
                     "risk": ("on" if ph[i] in rs["on"] else "off") if ph[i] else None,
                     "cb_usd_bn": _r(C["cb"][i], 1), "cb_cfx_bn": _r(C["cfx"][i], 1),
                     "ust_bn": _r(C["ust"][i], 0), "smb_bn": _r(C["smb"][i], 0),
                     "multiplier": _r(C["mult"][i], 4), "move_63d": _r(C["movea"][i], 1),
                     **{"leg_" + nm: _r(v[i], 1) for nm, v in C["leg_usd"].items()}})
    mlib.write_json(HIST_PATH, {"params": {"blend_g3": blend, "dead_band": band, "source": psrc},
                                "point_in_time": True, "rows": rows})
    return rows


def compute() -> dict:
    t0 = time.time()
    C, blend, band, psrc, cal, G, gs, d13, ph = _all()
    S, grid = C["S"], C["grid"]
    i = len(grid) - 1
    notes = []
    fed = C["fed"]
    wref, wval = fed.last()
    gap = None
    rb = S["WRESBAL"].at_ref(wref) if wref else None
    core_v = _FED_CORE.at_ref(wref) if _FED_CORE is not None and wref else None
    if rb is not None and core_v is not None:
        gap = core_v - rb / 1000
        if abs(gap) > rule("HW-FEDLIQ-DEF")["gap_alert_bn"]:
            notes.append(f"ALERT HW-FEDLIQ-DEF: FED_LIQ_CORE - WRESBAL = {gap:.0f}bn exceeds threshold")
    notes.append("Identity check uses FED_LIQ_CORE (before the RESPPLLOPNWW add-back), which is what equals "
                 "reserves; the add-back of the deferred asset (Howell) lifts FED_LIQ above WRESBAL by design.")
    now_v, now_d, now_notes = C["now"]
    notes += ["nowcast: " + "; ".join(now_notes)]

    legs_out = {"Fed": {"usd_bn": _r(C["fed_w"][i], 1), "local": _r(C["fed_w"][i], 1), "as_of": d2s(now_d or wref),
                        "source": "H.4.1 FED_LIQ (+daily nowcast)", "stale": INPUTS.get("WRESCRT", {}).get("stale"),
                        "kind": "net"}}
    for name, s, fac, conv, kind, src in C["legs"]:
        ref = s.asof_ref(TODAY)
        loc = s.asof(TODAY)
        legs_out[name] = {"usd_bn": _r(C["leg_usd"][name][i], 1), "local": _r(loc * fac if loc else None, 1),
                          "local_unit": {"ECB": "EUR bn", "BoJ": "JPY bn", "PBoC": "CNY bn", "BoE": "GBP bn"}[name],
                          "as_of": d2s(ref) if ref else None, "source": src, "stale": C["leg_stale"].get(name),
                          "kind": kind}
    if "BoE" not in legs_out:
        legs_out["BoE"] = {"usd_bn": None, "local": None, "as_of": None, "source": "BoE reserve money unavailable",
                           "stale": True, "kind": "missing"}
    for nm, lg in legs_out.items():
        if lg["stale"] and lg["kind"] != "missing":
            notes.append(f"{nm} leg STALE (as_of {lg['as_of']}): held at last local value, FX re-mark only; "
                         "its momentum contribution is therefore frozen (down-weighted)")
    stale_usd = sum(lg["usd_bn"] or 0 for lg in legs_out.values() if lg["stale"])
    tot = C["cb"][i]

    mv_ref, mv_val = C["mv"].last()
    rd = rule("HW-DXY-SENS")
    dx = S["DTWEXBGS"]
    dxy13 = 100 * (dx.asof(grid[i]) / dx.asof(grid[i - 13]) - 1) if dx.asof(grid[i - 13]) else None
    move13 = (C["movea"][i] - C["movea"][i - 13]) if C["movea"][i - 13] else None
    mv_now = C["mv"].asof(grid[i])
    mv_then = C["mv"].asof(grid[i - 13])
    oil_now, oil_then = S["DCOILWTICO"].asof(grid[i]), S["DCOILWTICO"].asof(grid[i - 13])
    hl = G["headline"][0]
    dgli = (hl[i] - hl[i - 13]) if hl[i] is not None and hl[i - 13] is not None else None
    h_dxy = rd["pts_per_10pct"] * dxy13 / 10 if dxy13 is not None else None
    h_move = rule("HW-MOVE-SENS")["pts_per_10"] * (mv_now - mv_then) / 10 if mv_now and mv_then else None
    h_oil = rule("HW-OIL-SENS")["pts_per_10usd"] * (oil_now - oil_then) / 10 if oil_now and oil_then else None
    known = sum(x for x in (h_dxy, h_move, h_oil) if x is not None)

    ccfg = rule("HW-CYCLE-65M")
    tro = s2d(ccfg["trough"])
    months = (TODAY - tro).days / 30.4375
    per = float(ccfg["period_months"])
    k = math.floor(months / per) + 1
    nxt = tro + dt.timedelta(days=round(k * per * 30.4375))

    rule("HW-CURVE-REGIME")
    y10, y2 = S["DGS10"], S["DGS2"]
    d10 = (y10.asof(grid[i]) - y10.asof(grid[i - 13])) * 100
    s_now = y10.asof(grid[i]) - y2.asof(grid[i])
    s_then = y10.asof(grid[i - 13]) - y2.asof(grid[i - 13])
    dss = (s_now - s_then) * 100
    regime = ("bull" if d10 < 0 else "bear") + " " + ("steepening" if dss > 0 else "flattening")

    # phase since
    since = None
    for j in range(i, -1, -1):
        if ph[j] != ph[i]:
            since = d2s(grid[j + 1])
            break
    rs = rule("HW-RISK-SWITCH")
    stale_inputs = sorted(k_ for k_, v in INPUTS.items() if v.get("stale"))
    out = {
        "as_of": d2s(grid[i]),
        "fed_liq": {"weekly_bn": _r(wval, 1), "weekly_as_of": d2s(wref), "nowcast_bn": _r(now_v, 1),
                    "nowcast_as_of": d2s(now_d) if now_d else None, "wresbal_bn": _r(rb / 1000 if rb else None, 1),
                    "wresbal_gap_bn": _r(gap, 1), "core_bn": _r(core_v, 1),
                    "deferred_asset_addback_bn": _r(-S["RESPPLLOPNWW"].at_ref(wref) / 1000, 1) if wref else None, "street_net_liq_bn": _r(C["street"].last()[1], 1),
                    "street_label": "street proxy WALCL-WDTGAL-RRPONTSYD (not Howell)", "rule": "HW-FEDLIQ-DEF"},
        "cb_liq": {"total_usd_bn": _r(tot, 1), "cfx_usd_bn": _r(C["cfx"][i], 1),
                   "cfx_note": "constant 2019-average FX", "stale_share_pct": _r(100 * stale_usd / tot, 1) if tot else None,
                   "legs": legs_out},
        "collateral": {"ust_mv_bn": _r(C["ust"][i], 0), "dgs10_ref_2019": _r(C["y_ref"], 3),
                       "smb_proxy_bn": _r(C["smb"][i], 0), "gl_proxy_simple_bn": _r(C["gl"][i], 0),
                       "label": "GL_PROXY_SIMPLE = (CB_LIQ_USD + UST_MV) x MULT_PROXY; a proxy, not Howell's $trn level"},
        "move": {"value": _r(mv_val, 2), "avg63": _r(C["movea"][i], 2), "mult_proxy": _r(C["mult"][i], 4),
                 "as_of": d2s(mv_ref) if mv_ref else None, "source": S["_move_src"], "rule": "HW-MOVE-MULT"},
        "dxy_13w_pct": _r(dxy13, 2),
        "gli": {"headline": _r(hl[i], 1), "fed": _r(G["fed"][0][i], 1), "cb": _r(G["cb"][0][i], 1),
                "smb": _r(G["smb"][0][i], 1), "g12_pct": _r(100 * G["headline"][2][i], 2) if G["headline"][2][i] is not None else None,
                "g3_pct": _r(100 * G["headline"][1][i], 2) if G["headline"][1][i] is not None else None,
                "params": {"blend_g3": blend, "dead_band": band, "source": psrc}},
        "gli_history_13w": [{"date": d2s(grid[j]), "gli": _r(hl[j], 1)} for j in range(max(0, i - 12), i + 1)],
        "phase": {"name": ph[i], "gli_s": _r(gs[i], 1), "d13": _r(d13[i], 2), "since": since,
                  "risk": ("on" if ph[i] in rs["on"] else "off") if ph[i] else None, "rule": "HW-PHASE-DEF"},
        "cycle_clock": {"fixed_months_since_trough": round(months, 1), "angle_deg": round(360 * (months % per) / per, 1),
                        "next_trough": d2s(nxt), "period_months": per, "rule": "HW-CYCLE-65M",
                        "note": "Howell's own fixed model (2026-12-06) says trough H2-2027; Dec-2022+65m gives the date above"},
        "curve": {"regime": regime, "d_dgs10_bp": _r(d10, 1), "d_2s10s_bp": _r(dss, 1), "rule": "HW-CURVE-REGIME"},
        "horsemen": {"window_weeks": 13, "d_gli": _r(dgli, 1), "dollar_pts": _r(h_dxy, 2), "move_pts": _r(h_move, 2),
                     "oil_pts": _r(h_oil, 2), "residual_cb_other_pts": _r(dgli - known, 2) if dgli is not None else None,
                     "inputs": {"dxy_13w_pct": _r(dxy13, 2), "move_13w_chg": _r(mv_now - mv_then if mv_now and mv_then else None, 1),
                                "wti_13w_chg_usd": _r(oil_now - oil_then if oil_now and oil_then else None, 2),
                                "move63_13w_chg": _r(move13, 1)},
                     "rules": ["HW-DXY-SENS", "HW-MOVE-SENS", "HW-OIL-SENS"]},
        "inputs": INPUTS,
        "rules_used": _RULES_USED,
        "calibration": ({"chosen": cal["chosen"], "in_sample_2023_2025": {k_: cal["in_sample_2023_2025"].get(k_) for k_ in
                         ("phase_agree_pct", "phase_n", "gli_corr", "direction_agree_pct", "direction_n", "yoy_corr", "g3_corr")},
                         "out_of_sample_2026": {k_: cal["out_of_sample_2026"].get(k_) for k_ in
                                                ("phase_agree_pct", "phase_n", "gli_corr", "direction_agree_pct", "direction_n", "yoy_corr", "g3_corr")},
                         "turning_points": cal.get("turning_points"), "source": psrc} if cal else None),
        "stale_inputs": stale_inputs,
        "notes": notes + [
            "FED_LIQ uses week-average WRESCRT/WTREGEN/WCURCIR (FRED has no Wednesday-level Reserve Bank Credit) "
            "with Wednesday-level WLRRAL and RESPPLLOPNWW, exactly as the audit's check; compared with WRESBAL (week avg).",
            "Nowcast signs: -ΔTGA, -ΔON RRP, +Δrepo(SRF) since the H.4.1 Wednesday; WLRRAL foreign pool held constant.",
            "BoJ leg is gross total assets (JPNASSETS); BoE reserve money (IFS) ends mid-2025 (stale); PBoC reserve money from IMF IFS ends mid-2025 (stale).",
            "UST collateral = debt held by the public (includes non-marketable) x exp(-6*(DGS10-DGS10_2019)/100).",
        ],
        "runtime_s": round(time.time() - t0, 1),
    }
    return out


if __name__ == "__main__":
    t = time.time()
    c = compute()
    trim = {k: v for k, v in c.items() if k not in ("inputs", "rules_used")}
    trim["inputs"] = {k: {kk: v.get(kk) for kk in ("value", "as_of", "stale")} for k, v in c["inputs"].items()}
    print(json.dumps(trim, indent=1, default=str))
    cal = calibrate()
    print(json.dumps({k: v for k, v in cal.items() if k != "grid"}, indent=1, default=str))
    h = history()
    print(f"history rows {len(h)}; total {time.time() - t:.1f}s", file=sys.stderr)
