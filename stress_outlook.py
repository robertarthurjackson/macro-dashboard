"""Regime line, scenario tracker, asset behaviour and weekly digest
-> site/data/stress/outlook.json.

  dials      five readings that together name the regime
  regime     squeeze | orderly_ease | quiet_print | big_print | mixed, with weekly history
  scenarios  four paths, each a checklist of conditions with current status
  assets     how gold, bitcoin, stocks and long bonds did in each regime since 2003
  digest     what changed over the last week

Everything is a rule-based description of current and past readings. The asset
table reports history with episode counts; it is not a forecast.

Runs after absorption (reads absorption.json, indicators.json, leading.json and
the liquidity composite). Daily snapshots for the digest are kept in
seed/stress/outlook_history.json.
"""
import json
import logging
import math
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from stress_common import DATA_DIR, dump, fred_series, load_seed, now_iso, save_seed, source

logger = logging.getLogger("stress.outlook")

OUT = "outlook.json"
SEED = "outlook_history.json"
START = "2003-01-01"
W13 = 13                         # weeks in a quarter
RY_MOVE = 0.15                   # pts over 3 months that count as real yields rising / falling
POLICY_GAP = 0.25                # pts between the 2y yield and fed funds that count as hikes / cuts priced
QUIET_PRINT, BIG_PRINT = 25, 150  # $bn growth in the Fed balance sheet over 13 weeks
REPO_TIGHT, REPO_SCARCE = 20, 60  # % of ordinary days with repo above the Fed's reserve rate
MIN_EPISODE_WEEKS = 4

REGIMES = {
    "squeeze": ("Squeeze", "#f05252",
                "Real yields are rising or rate hikes are priced, liquidity is shrinking, and the Fed is not adding reserves."),
    "orderly_ease": ("Orderly ease", "#2fd18c",
                     "Real yields are falling or cuts are priced and liquidity is growing, without the Fed's balance sheet expanding."),
    "quiet_print": ("Quiet print", "#f5a623",
                    f"The Fed's balance sheet is growing by ${QUIET_PRINT}-{BIG_PRINT}bn a quarter: reserves are being added without a programme."),
    "big_print": ("Big print", "#4f9eff",
                  f"The Fed's balance sheet is growing by more than ${BIG_PRINT}bn a quarter: QE or an emergency response."),
    "mixed": ("Mixed", "#8a93ad", "The dials disagree; no regime has two of three signals."),
}
ASSETS = (("GLD", "Gold"), ("BTC-USD", "Bitcoin"), ("SPY", "US stocks"), ("TLT", "Long Treasuries"))


def _load(path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        logger.warning("outlook: %s unavailable (%s)", path.name, exc)
        return {}


def _f(v, d=2):
    try:
        v = float(v)
        return round(v, d) if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _usd(bn, signed=True) -> str:
    if bn is None:
        return "n/a"
    sign = "-" if bn < 0 else ("+" if signed else "")
    a = abs(bn)
    return f"{sign}${a / 1000:.2f} tn" if a >= 1000 else f"{sign}${a:.0f} bn"


def _weekly(s: pd.Series) -> pd.Series:
    return s.resample("W-FRI").last().ffill(limit=4)


def _hist(s: pd.Series, d=2, start="2018-01-01") -> list:
    s = s[s.index >= start].dropna()
    return [[t.strftime("%Y-%m-%d"), round(float(v), d)] for t, v in s.items()]


# ── inputs ──────────────────────────────────────────────────────────────────

def fetch_inputs(sources: list) -> pd.DataFrame:
    """Weekly (Friday) frame of the five dial inputs since START."""
    cols = {}

    def grab(name, fn, label):
        try:
            s = fn()
            cols[name] = _weekly(s)
            sources.append(source(label, "ok", s.index[-1].strftime("%Y-%m-%d")))
        except Exception as exc:  # noqa: BLE001
            logger.warning("outlook input %s failed: %s", name, exc)
            sources.append(source(label, "error", None, f"{type(exc).__name__}: {exc}"[:200]))

    grab("real_yield", lambda: fred_series("DFII10", START), "FRED DFII10 (10y real yield)")
    grab("dgs2", lambda: fred_series("DGS2", START), "FRED DGS2")
    grab("dff", lambda: fred_series("DFF", START), "FRED DFF (effective fed funds)")
    def fed_liq():
        # Howell: Reserve Bank credit - TGA - reverse repos - currency (+ deferred-asset add-back), $bn.
        # Not WALCL: the gross balance sheet is not what reaches markets. Dated at the H.4.1 release (Wed + 1d).
        parts = {k: fred_series(k, START) for k in ("WRESCRT", "WTREGEN", "WLRRAL", "WCURCIR")}
        loss = fred_series("RESPPLLOPNWW", START).reindex(parts["WRESCRT"].index, method="ffill").fillna(0.0)
        s = (parts["WRESCRT"] - parts["WTREGEN"] - parts["WLRRAL"] - parts["WCURCIR"] - loss).dropna() / 1000
        s.index = s.index + pd.Timedelta(days=1)
        return s

    grab("walcl", fed_liq, "FRED Fed Liquidity (WRESCRT-WTREGEN-WLRRAL-WCURCIR)")
    try:
        cpi_m = fred_series("CPIAUCSL", "2001-01-01")
        cpi_yoy = (cpi_m / cpi_m.shift(12) - 1).mul(100).dropna()
        sources.append(source("FRED CPIAUCSL", "ok", cpi_m.index[-1].strftime("%Y-%m-%d")))
    except Exception as exc:  # noqa: BLE001
        cpi_yoy = None
        sources.append(source("FRED CPIAUCSL", "error", None, str(exc)[:200]))

    def liq():
        j = _load(DATA_DIR.parent / "liq_headline_all.json")
        s = pd.Series({pd.Timestamp(p["ts"]): p["value"] for p in j.get("smoothed") or []}, dtype=float)
        if s.empty:
            raise ValueError("liq_headline_all.json has no smoothed composite")
        return s.sort_index()

    def liq_yoy():
        j = _load(DATA_DIR.parent / "liq_headline_all.json")
        s = pd.Series({pd.Timestamp(p["ts"]): p["value"] for p in j.get("yoy") or []}, dtype=float)
        if s.empty:
            raise ValueError("no yoy")
        return s.sort_index()

    def repo():
        import stress_leading
        return stress_leading.sofr_above_iorb()

    grab("liq", liq, "Liquidity composite (liq_headline_all.json, smoothed)")
    grab("liq_yoy", liq_yoy, "Liquidity composite YoY")
    grab("repo_share", repo, "Days SOFR above IORB, ex month-end (FRED)")
    df = pd.DataFrame(cols)
    if "real_yield" in df:
        df["ry_chg"] = df["real_yield"] - df["real_yield"].shift(W13)
    if "dgs2" in df and "dff" in df:
        df["policy_gap"] = df["dgs2"] - df["dff"]
    if "walcl" in df:
        df["bs13"] = df["walcl"] - df["walcl"].shift(W13)
    if "liq" in df:
        df["liq_chg"] = df["liq"] - df["liq"].shift(W13)
    df.attrs["cpi_yoy"] = cpi_yoy
    return df


# ── regime ──────────────────────────────────────────────────────────────────

def classify(df: pd.DataFrame) -> pd.Series:
    def one(r):
        bs = r.get("bs13")
        if bs is not None and not np.isnan(bs):
            if bs >= BIG_PRINT:
                return "big_print"
            if bs >= QUIET_PRINT:
                return "quiet_print"
        sq = ea = n = 0
        for col, up, dn in (("ry_chg", RY_MOVE, -RY_MOVE), ("policy_gap", POLICY_GAP, -POLICY_GAP)):
            v = r.get(col)
            if v is None or np.isnan(v):
                continue
            n += 1
            sq += v >= up
            ea += v <= dn
        v = r.get("liq_chg")
        if v is not None and not np.isnan(v):
            n += 1
            sq += v < 0
            ea += v > 0
        if n < 2:
            return None
        if sq >= 2 and sq > ea:
            return "squeeze"
        if ea >= 2 and ea > sq:
            return "orderly_ease"
        return "mixed"
    return df.apply(one, axis=1).dropna()


def _episodes(reg: pd.Series) -> list:
    out, start, cur, prev = [], None, None, None
    for t, r in reg.items():
        if r != cur:
            if cur is not None:
                out.append((cur, start, prev))
            cur, start = r, t
        prev = t
    if cur is not None:
        out.append((cur, start, prev))
    return out


def build_assets(reg: pd.Series, sources: list) -> dict:
    """Next-week returns grouped by the regime in force at the start of the week."""
    try:
        import yfinance as yf
        px = yf.download([a for a, _ in ASSETS], start=START, progress=False, auto_adjust=True)["Close"]
        px.index = pd.to_datetime(px.index).tz_localize(None)
        wk = px.resample("W-FRI").last()
        sources.append(source("yfinance GLD, BTC-USD, SPY, TLT (total return)", "ok", px.index[-1].strftime("%Y-%m-%d")))
    except Exception as exc:  # noqa: BLE001
        logger.warning("asset prices failed: %s", exc)
        sources.append(source("yfinance GLD, BTC-USD, SPY, TLT", "error", None, str(exc)[:200]))
        return {}
    fwd = np.log(wk.shift(-1) / wk)       # return over the week after the regime is observed
    eps = [e for e in _episodes(reg) if (e[2] - e[1]).days >= 7 * (MIN_EPISODE_WEEKS - 1)]
    rows = []
    for rid in list(REGIMES) + ["all"]:
        idx = reg.index if rid == "all" else reg.index[reg == rid]
        cells = {}
        for tic, name in ASSETS:
            r = fwd[tic].reindex(idx).dropna()
            if len(r) < 8:
                cells[name] = None
                continue
            ep_pos = ep_n = 0
            if rid != "all":
                for e_r, a, b in eps:
                    if e_r != rid:
                        continue
                    seg = fwd[tic][(fwd.index >= a) & (fwd.index <= b)].dropna()
                    if len(seg) >= MIN_EPISODE_WEEKS:
                        ep_n += 1
                        ep_pos += seg.sum() > 0
            cells[name] = {"ann": _f((math.exp(r.mean() * 52) - 1) * 100, 1), "weeks": int(len(r)),
                           "years": _f(len(r) / 52, 1), "episodes": ep_n or None, "episodes_up": ep_pos if ep_n else None,
                           "from": r.index[0].strftime("%Y-%m")}
        rows.append({"id": rid, "label": "All periods" if rid == "all" else REGIMES[rid][0],
                     "weeks": int(len(idx)), "share_pct": _f(100 * len(idx) / len(reg), 0), "cells": cells})
    return {"assets": [n for _, n in ASSETS], "rows": rows, "since": reg.index[0].strftime("%Y-%m"),
            "note": "Annualised return in the weeks after each regime was in force, total-return ETFs (GLD from 2004, "
                    "TLT from 2002, bitcoin from late 2014). An episode is an unbroken run of at least "
                    f"{MIN_EPISODE_WEEKS} weeks. There have been only a few liquidity cycles since 2003, so treat "
                    "this as a description of the past, not an expected return; cells built on few episodes are weak evidence."}


# ── dials ───────────────────────────────────────────────────────────────────

def build_dials(df: pd.DataFrame, ind: dict, lead: dict, absn: dict) -> list:
    last, wk = df.ffill().iloc[-1], df.ffill().iloc[-2]

    def state(col, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ("n/a", "neutral")
        if col == "ry_chg":
            return ("rising", "bad") if v >= RY_MOVE else ("falling", "good") if v <= -RY_MOVE else ("flat", "neutral")
        if col == "liq_chg":
            return ("contracting", "bad") if v < 0 else ("expanding", "good")
        if col == "repo_share":
            return ("scarce", "bad") if v >= REPO_SCARCE else ("tightening", "warn") if v >= REPO_TIGHT else ("abundant", "good")
        if col == "bs13":
            return (("surging", "good") if v >= BIG_PRINT else ("growing", "warn") if v >= QUIET_PRINT
                    else ("shrinking", "bad") if v <= -QUIET_PRINT else ("flat", "neutral"))
        if col == "policy_gap":
            return ("hikes priced", "bad") if v >= POLICY_GAP else ("cuts priced", "good") if v <= -POLICY_GAP else ("no change priced", "neutral")
        return ("n/a", "neutral")

    def asof(col):
        s = df[col].dropna() if col in df else pd.Series(dtype=float)
        return min(s.index[-1], pd.Timestamp(date.today())).strftime("%Y-%m-%d") if len(s) else None

    def dial(did, label, col, value, detail, hist_col, d=2, what=""):
        v = last.get(col)
        st, tone = state(col, v)
        st0, _ = state(col, wk.get(col))
        return {"id": did, "label": label, "state": st, "tone": tone, "state_week_ago": st0, "num": _f(v, 2),
                "changed": st != st0 and st0 != "n/a", "value": value, "detail": detail, "what": what,
                "as_of": asof(hist_col), "history": _hist(df[hist_col], d) if hist_col in df else []}

    def g(col):
        v = last.get(col)
        return None if v is None or np.isnan(v) else float(v)

    ry, ryc, pg, bs, lq, ly, rp = (g(c) for c in ("real_yield", "ry_chg", "policy_gap", "bs13", "liq_chg", "liq_yoy", "repo_share"))
    ff = None
    try:
        curve = _load(DATA_DIR.parent / "fwd_fedfunds.json").get("curve") or []
        if curve and g("dff") is not None:
            tgt = (pd.Timestamp(date.today()) + pd.DateOffset(months=12)).strftime("%Y-%m")
            pt = next((c for c in curve if c["delivery_month"][:7] >= tgt), curve[-1])
            ff = f"Futures put fed funds at {pt['implied_rate']:.2f}% in {pt['delivery_month'][:7]}, against {g('dff'):.2f}% now."
    except Exception:  # noqa: BLE001
        pass
    return [
        dial("real_yield", "Real yields", "ry_chg", f"{ry:.2f}%" if ry is not None else "n/a",
             f"{ryc * 100:+.0f} bp over 3 months" if ryc is not None else "", "real_yield",
             what="The 10-year Treasury yield after expected inflation. Rising real yields squeeze assets that pay no income."),
        dial("liquidity", "Liquidity", "liq_chg", f"{ly:+.1f}% YoY" if ly is not None else "n/a",
             "3-month direction of the liquidity composite", "liq_yoy", 1,
             what="The Liquidity tab's composite of central-bank, private and cross-border liquidity."),
        dial("repo", "Repo scarcity", "repo_share", f"{rp:.0f}% of days" if rp is not None else "n/a",
             "ordinary days with repo above the Fed's reserve rate", "repo_share", 1,
             what="How often overnight repo trades above what the Fed pays on reserves. Persistent readings mean cash is short."),
        dial("fed_bs", "Fed balance sheet", "bs13", _usd(bs) if bs is not None else "n/a",
             "change over 3 months", "walcl", 0,
             what="Growth in the Fed's assets creates reserves. This is the print."),
        dial("policy", "Policy path priced", "policy_gap", f"{pg:+.2f} pts" if pg is not None else "n/a",
             "2-year yield minus fed funds" + (f". {ff}" if ff else ""), "policy_gap", 2,
             what="A 2-year yield above the fed funds rate means the market expects hikes; below means cuts."),
    ]


# ── scenarios ───────────────────────────────────────────────────────────────

def build_scenarios(df: pd.DataFrame, ind: dict, lead: dict, absn: dict) -> list:
    last = df.ffill().iloc[-1]

    def g(col):
        v = last.get(col)
        return None if v is None or np.isnan(v) else float(v)

    def cond(label, reading, met):
        return {"label": label, "reading": reading, "met": None if met is None else bool(met)}

    def ok(v, test):
        return None if v is None else test(v)

    ry, ryc, pg, bs, lq, ly, rp = (g(c) for c in ("real_yield", "ry_chg", "policy_gap", "bs13", "liq_chg", "liq_yoy", "repo_share"))
    cpi = df.attrs.get("cpi_yoy")
    cpi = cpi if cpi is not None else pd.Series(dtype=float)
    cpi_now = float(cpi.iloc[-1]) if len(cpi) else None
    cpi_6m = float(cpi.iloc[-7]) if len(cpi) > 7 else None
    rows = {r["label"]: r for r in (absn.get("tracker") or {}).get("rows") or []}
    bills13 = (rows.get("of which Treasury bills") or {}).get("chg_13w")
    res13 = (rows.get("Bank reserves") or {}).get("chg_13w")

    def iv(iid):
        x = ind.get(iid) or {}
        return x.get("latest") if x.get("status") == "ok" else None
    srf, move = iv("srf_usage"), iv("move")
    us_auc = (((absn.get("questions") or [{}, {}])[1] if len(absn.get("questions") or []) > 1 else {})
              .get("detail", {}).get("auctions_by_country", {}).get("US") or {})
    ry_txt = f"{ry:.2f}%, {ryc * 100:+.0f} bp in 3 months" if ry is not None and ryc is not None else "n/a"
    pg_txt = f"2-year yield {pg:+.2f} pts against fed funds" if pg is not None else "n/a"
    bs_txt = f"{_usd(bs)} over 3 months" if bs is not None else "n/a"
    rp_txt = f"{rp:.0f}% of ordinary days" if rp is not None else "n/a"
    spec = [
        ("squeeze", "Tightening continues with no relief from the Fed.", [
            cond("Real 10-year yield is not falling", ry_txt, ok(ryc, lambda v: v > -RY_MOVE)),
            cond("The market prices rate hikes", pg_txt, ok(pg, lambda v: v >= POLICY_GAP)),
            cond("The liquidity composite is contracting", f"{ly:+.1f}% YoY" if ly is not None else "n/a", ok(lq, lambda v: v < 0)),
            cond(f"The Fed is adding less than ${QUIET_PRINT}bn a quarter", bs_txt, ok(bs, lambda v: v < QUIET_PRINT)),
        ]),
        ("orderly_ease", "Inflation cools, hikes are priced out and real yields drift down, with nothing breaking.", [
            cond("Inflation is falling (CPI down 0.3 pts or more in 6 months)",
                 f"{cpi_now:.2f}%, from {cpi_6m:.2f}% six months ago" if cpi_now is not None and cpi_6m is not None else "n/a",
                 None if cpi_now is None or cpi_6m is None else cpi_now <= cpi_6m - 0.3),
            cond("The market prices no hikes", pg_txt, ok(pg, lambda v: v < POLICY_GAP)),
            cond("Real 10-year yield is falling", ry_txt, ok(ryc, lambda v: v <= -RY_MOVE)),
            cond(f"Funding is calm (repo above the reserve rate under {REPO_TIGHT}% of days)", rp_txt, ok(rp, lambda v: v < REPO_TIGHT)),
        ]),
        ("quiet_print", "The Fed adds reserves steadily through bill purchases, enough to keep repo contained.", [
            cond(f"Fed balance sheet growing ${QUIET_PRINT}-{BIG_PRINT}bn a quarter", bs_txt,
                 ok(bs, lambda v: QUIET_PRINT <= v < BIG_PRINT)),
            cond("Fed Treasury bill holdings are rising", f"{_usd(bills13)} over 3 months" if bills13 is not None else "n/a",
                 ok(bills13, lambda v: v >= 15)),
            cond("Bank reserves are rising", f"{_usd(res13)} over 3 months" if res13 is not None else "n/a", ok(res13, lambda v: v > 0)),
            cond(f"Repo is contained (above the reserve rate under {REPO_SCARCE}% of days)", rp_txt, ok(rp, lambda v: v < REPO_SCARCE)),
        ]),
        ("big_print", "Funding markets break and the Fed buys in size, as in September 2019 and March 2020.", [
            cond(f"Repo above the Fed's reserve rate on {REPO_SCARCE}% or more of ordinary days", rp_txt, ok(rp, lambda v: v >= REPO_SCARCE)),
            cond("The Fed's standing repo facility is in use ($5bn or more)", f"${srf:.1f} bn" if srf is not None else "n/a",
                 ok(srf, lambda v: v >= 5)),
            cond("Bond volatility is spiking (MOVE at 130 or above)", f"{move:.0f}" if move is not None else "n/a", ok(move, lambda v: v >= 130)),
            cond("Recent US auctions score weak", f"{us_auc.get('label', 'n/a')} ({us_auc.get('weak', '?')} weak of the last {us_auc.get('n', '?')})",
                 None if not us_auc else us_auc.get("label") == "weak"),
            cond(f"Fed balance sheet growing more than ${BIG_PRINT}bn a quarter", bs_txt, ok(bs, lambda v: v >= BIG_PRINT)),
        ]),
    ]
    out = []
    for sid, desc, conds in spec:
        known = [c for c in conds if c["met"] is not None]
        met = sum(c["met"] for c in known)
        status = ("in place" if known and met == len(known) else "developing" if known and met * 2 >= len(known)
                  else "early signs" if met else "no sign")
        out.append({"id": sid, "label": REGIMES[sid][0], "color": REGIMES[sid][1], "description": desc,
                    "met": met, "total": len(known), "status": status, "conditions": conds})
    return out


# ── digest ──────────────────────────────────────────────────────────────────

def build_digest(reg: pd.Series, dials: list, scenarios: list, absn: dict) -> dict:
    today = date.today().isoformat()
    flags = {f["id"]: f["label"] for f in absn.get("flags") or []}
    verdicts = {q["id"]: q["verdict"]["label"] for q in absn.get("questions") or []}
    snap = {"regime": reg.iloc[-1], "flags": flags, "verdicts": verdicts,
            "scenarios": {s["id"]: [s["met"], s["total"], s["status"]] for s in scenarios},
            "dials": {d["id"]: [d["state"], d["value"]] for d in dials}}
    hist = (load_seed(SEED, {}) or {}).get("snapshots", {})
    cutoff = (date.today() - timedelta(days=7)).isoformat()
    older = sorted(k for k in hist if k <= cutoff)
    base_date = older[-1] if older else None
    base = hist.get(base_date) if base_date else None
    items = []

    def add(kind, text, tone="neutral"):
        items.append({"kind": kind, "text": text, "tone": tone})

    now_r, prev_r = reg.iloc[-1], reg.iloc[-2] if len(reg) > 1 else None
    weeks = 1
    while weeks < len(reg) and reg.iloc[-weeks - 1] == now_r:
        weeks += 1
    if prev_r and prev_r != now_r:
        add("regime", f"Regime changed from {REGIMES[prev_r][0]} to {REGIMES[now_r][0]}.", "bad")
    else:
        add("regime", f"Regime unchanged: {REGIMES[now_r][0]} for {weeks} week{'s' if weeks != 1 else ''}.")
    for d in dials:
        if d["changed"]:
            add("dial", f"{d['label']} moved from {d['state_week_ago']} to {d['state']} ({d['value']}).",
                d["tone"] if d["tone"] in ("good", "bad", "warn") else "neutral")
    if base:
        new = [v for k, v in flags.items() if k not in base.get("flags", {})]
        gone = [v for k, v in base.get("flags", {}).items() if k not in flags]
        if new:
            add("flag", "New flags: " + ", ".join(new) + ".", "bad")
        if gone:
            add("flag", "Flags cleared: " + ", ".join(gone) + ".", "good")
        for k, v in verdicts.items():
            b = base.get("verdicts", {}).get(k)
            if b and b != v:
                add("verdict", f"{k.capitalize()} verdict changed from {b} to {v}.", "warn")
        for s in scenarios:
            b = base.get("scenarios", {}).get(s["id"])
            if b and b[0] != s["met"]:
                add("scenario", f"{s['label']}: {s['met']} of {s['total']} conditions met, was {b[0]} of {b[1]}.",
                    "warn")
        if len(items) == 1:
            add("none", "No dial changed state, no flags appeared or cleared, and no verdict moved.")
    else:
        add("none", "Flag, verdict and scenario changes will appear here once a week of daily snapshots has built up.")
    hist[today] = snap
    keep = (date.today() - timedelta(days=120)).isoformat()
    try:
        save_seed(SEED, {"fetched_at": now_iso(), "snapshots": {k: v for k, v in sorted(hist.items()) if k >= keep}})
    except Exception as exc:  # noqa: BLE001
        logger.warning("outlook seed save failed: %s", exc)
    return {"as_of": today, "compared_with": base_date, "items": items, "weeks_in_regime": weeks}


# ── assembly ────────────────────────────────────────────────────────────────

def build_outlook() -> dict:
    t0 = time.time()
    sources = []
    ind = {x["id"]: x for x in _load(DATA_DIR / "indicators.json").get("indicators") or []}
    lead = {x["id"]: x for x in _load(DATA_DIR / "leading.json").get("series") or []}
    absn = _load(DATA_DIR / "absorption.json")
    df = fetch_inputs(sources)
    reg = classify(df)
    if reg.empty:
        raise ValueError("no regime could be classified: inputs missing")
    rid = reg.iloc[-1]
    dials = build_dials(df, ind, lead, absn)
    scenarios = build_scenarios(df, ind, lead, absn)
    digest = build_digest(reg, dials, scenarios, absn)
    eps = _episodes(reg)
    payload = {
        "generated_at": now_iso(), "sources": sources,
        "regime": {"id": rid, "label": REGIMES[rid][0], "color": REGIMES[rid][1], "description": REGIMES[rid][2],
                   "as_of": min(reg.index[-1], pd.Timestamp(date.today())).strftime("%Y-%m-%d"), "since": eps[-1][1].strftime("%Y-%m-%d"),
                   "weeks": digest["weeks_in_regime"],
                   "summary": ", ".join(d["state"] if d["id"] == "policy" else f"{d['label'].lower()} {d['state']}"
                                        for d in dials)},
        "regimes": [{"id": k, "label": v[0], "color": v[1], "description": v[2]} for k, v in REGIMES.items()],
        "dials": dials, "scenarios": scenarios, "assets": build_assets(reg, sources), "digest": digest,
        "history": [[t.strftime("%Y-%m-%d"), r] for t, r in reg[reg.index >= "2008-01-01"].items()],
        "method": {
            "regime": f"Checked weekly, in order. Big print: Fed balance sheet up ${BIG_PRINT}bn or more over 13 weeks. "
                      f"Quiet print: up ${QUIET_PRINT}-{BIG_PRINT}bn. Otherwise three signals vote: real 10y yield change "
                      f"over 13 weeks (beyond {RY_MOVE * 100:.0f}bp either way), 2y yield minus fed funds (beyond "
                      f"{POLICY_GAP} pts), and the 13-week direction of the liquidity composite (from 2015). Two votes "
                      "for tightening is a squeeze, two for easing is an orderly ease, anything else is mixed. "
                      "Repo scarcity is shown as a dial but does not vote: it has too little history.",
            "scenarios": "Each scenario lists conditions checked against current readings. In place = all met, "
                         "developing = half or more, early signs = at least one.",
            "caveat": "A description of readings, not a forecast and not advice. The repo's own backtest found no "
                      "predictive power in the stress scores.",
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    dump(OUT, payload)
    return payload


if __name__ == "__main__":
    import fred_client  # noqa: F401  (loads FRED_API_KEY from .env)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    p = build_outlook()
    r = p["regime"]
    print(f"REGIME {r['label']} since {r['since']} ({r['weeks']}w): {r['summary']}")
    for d in p["dials"]:
        print(f"  {d['label']:20s} {d['state']:18s} {d['value']:14s} {d['detail'][:90]} (as of {d['as_of']})")
    for s in p["scenarios"]:
        print(f"\n{s['label']}: {s['status']} ({s['met']}/{s['total']})")
        for c in s["conditions"]:
            print(f"   {'Y' if c['met'] else '-' if c['met'] is None else 'n'} {c['label']}: {c['reading']}")
    print()
    a = p["assets"]
    for row in a.get("rows", []):
        print(f"{row['label']:14s} {row['weeks']:5d}w {row['share_pct']}% | " + " | ".join(
            f"{n} {c['ann']:+.0f}% ({c['episodes_up']}/{c['episodes']} eps, {c['years']}y)" if c else f"{n} n/a"
            for n, c in row["cells"].items()))
    print("\nDigest:", p["digest"]["compared_with"])
    for i in p["digest"]["items"]:
        print("  -", i["text"])
    import collections
    print(collections.Counter(x[1] for x in p["history"]))
    for s in p["sources"]:
        if s["status"] != "ok":
            print("SOURCE", s)
