"""Payload builders for the static site — mirrors the private dashboard's
FastAPI responses (api.py) so the extracted frontend works unchanged.
"""
from datetime import date, timedelta
from typing import Optional

import database as db
import forward_curves as _fc
import liquidity as _liq
import howell_liquidity as _hw
import macro_collector


# ── shared helpers (ported from api.py) ───────────────────────────────────────

def _liq_filter_days(series, days):
    if days == 0 or not series:
        return series
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    return [(t, v) for t, v in series if t >= cutoff]


def _liq_to_obs(series):
    return [{"ts": t, "value": v} for t, v in series]


def _macro_obs(sid, days):
    rows = db.get_macro_series(sid, days=days if days else 30000)
    return [{"ts": r["ts"], "value": r["value"]} for r in rows]


# ── macro ─────────────────────────────────────────────────────────────────────

COMPUTED_SERIES = [
    "2s10s", "5s30s", "sofr_iorb", "fr_de_10y", "reserves_gdp", "ample_reserves",
    "cpi_yoy", "pce_yoy", "core_cpi_yoy",
    "walcl_13w", "gld_flow_4w", "ibit_flow_4w",
    "rstar_market", "policy_gap", "rv10y_20d", "walcl_accel",
    "true_ie_gross", "true_ie_net", "interest_pct_rev", "avg_debt_rate",
    "srf_turn", "srf_stress",
]

COMPUTED_META = [
    ("2s10s",          "2s10s Spread",            "Global & Spreads",  "bps"),
    ("5s30s",          "5s30s Spread",            "Global & Spreads",  "bps"),
    ("sofr_iorb",      "SOFR − IORB",             "Global & Spreads",  "bps"),
    ("fr_de_10y",      "France−Germany 10Y (OAT−Bund)", "Global & Spreads", "bps"),
    ("reserves_gdp",   "Bank Reserves / GDP",     "Fed Balance Sheet", "%"),
    ("ample_reserves", "Ample Reserves Indicator","Fed Balance Sheet", "%"),
    ("cpi_yoy",        "CPI (YoY)",               "Inflation",         "%"),
    ("core_cpi_yoy",   "Core CPI (YoY)",          "Inflation",         "%"),
    ("pce_yoy",        "Core PCE (YoY)",          "Inflation",         "%"),
    ("srf_stress",     "SRF Usage (ex-turn)",     "Money & Credit",    "$B"),
    ("rstar_market",   "R-star (market 5y5y real)","US Rates",         "%"),
    ("policy_gap",     "Policy Gap (real FF − r*)","US Rates",         "%"),
    ("true_ie_gross",  "True Interest Exp (Gromen, % receipts)", "Fiscal", "%"),
    ("true_ie_net",    "True Interest Exp (net payroll, % receipts)", "Fiscal", "%"),
    ("interest_pct_rev","Interest / Tax Receipts","Fiscal",            "%"),
    ("avg_debt_rate",  "Avg Rate on Federal Debt","Fiscal",            "%"),
    ("walcl_13w",      "Fed Liquidity Growth (13W ann.)","Debasement Watch",  "%"),
    ("gld_flow_4w",    "GLD Flow (4W Δ tonnes)",  "Debasement Watch",  "%"),
    ("ibit_flow_4w",   "IBIT Flow (4W Δ BTC)",    "Debasement Watch",  "%"),
]

_SKIP_IN_OVERVIEW = {"CPIAUCNS", "PCEPILFE", "CPILFENS", "GDP", "TLAACBW027SBOG",
                     "W006RC1Q027SBEA", "W823RC1Q027SBEA", "W824RC1Q027SBEA",
                     "W729RC1Q027SBEA", "W826RC1Q027SBEA", "W780RC1Q027SBEA",
                     "GFDEBTN"}


def _build_indicator(meta: dict, rows: list[dict]) -> Optional[dict]:
    if not rows:
        return None
    today = date.today()
    ytd_anchor = date(today.year, 1, 1).isoformat()
    latest = rows[-1]
    latest_dt = date.fromisoformat(latest["ts"])
    prior = rows[-2] if len(rows) >= 2 else None
    month_ago = next((r for r in reversed(rows[:-1])
                      if (latest_dt - date.fromisoformat(r["ts"])).days >= 30), None)
    ytd = next((r for r in rows if r["ts"] >= ytd_anchor), None)
    return {
        **meta,
        "latest_ts": latest["ts"],
        "latest_value": latest["value"],
        "change_1d":  (latest["value"] - prior["value"])     if prior     else None,
        "change_30d": (latest["value"] - month_ago["value"]) if month_ago else None,
        "change_ytd": (latest["value"] - ytd["value"])       if ytd       else None,
    }


def build_macro_overview(index_rows: dict[str, list[dict]]) -> dict:
    """index_rows: {"VIX": [{ts,value}...], "VVIX": [...]} from yfinance."""
    out: list[dict] = []
    for meta in db.list_macro_metadata():
        if meta["series_id"] in _SKIP_IN_OVERVIEW:
            continue
        rows = db.get_macro_series(meta["series_id"])
        ind = _build_indicator(meta, rows)
        if ind:
            out.append(ind)
    for sid, name, cat, units in COMPUTED_META:
        try:
            rows = macro_collector.get_computed_series(sid)
        except ValueError:
            continue
        ind = _build_indicator(
            {"series_id": sid, "display_name": name, "category": cat,
             "units": units, "frequency": "daily", "source": "computed"}, rows)
        if ind:
            out.append(ind)
    for sym in ("VIX", "VVIX"):
        ind = _build_indicator(
            {"series_id": sym, "display_name": sym, "category": "Commodities & Vol",
             "units": "Index", "frequency": "daily", "source": "yfinance"},
            index_rows.get(sym, []))
        if ind:
            out.append(ind)
    return {"indicators": out}


def build_series(sid: str) -> dict:
    if sid.lower() in {s.lower() for s in COMPUTED_SERIES}:
        rows = macro_collector.get_computed_series(sid)
        return {"series_id": sid, "computed": True, "observations": rows, "count": len(rows)}
    rows = db.get_macro_series(sid)
    return {"series_id": sid, "computed": False, "observations": rows, "count": len(rows)}


# ── forward curves ────────────────────────────────────────────────────────────

def build_fwd_treasury() -> dict:
    return _fc.compute_forward_treasury_curves(None)


def build_fwd_fedfunds() -> dict:
    import cme_client
    rows = cme_client.get_fed_funds_settlements()
    return {
        "as_of": date.today().isoformat() if rows else None,
        "curve": rows,
        "fomc_meetings": _fc.FOMC_MEETINGS,
        "source": "yfinance",
    }


# ── liquidity (ported from api.py) ────────────────────────────────────────────

def _hw_weekly(days: int) -> list[dict]:
    rows = _hw.history()
    if days and rows:
        cut = (date.fromisoformat(rows[-1]["date"]) - timedelta(days=days)).isoformat()
        rows = [r for r in rows if r["date"] >= cut]
    return rows


def build_liq_headline(days: int) -> dict:
    """Howell-style headline. All series come from howell_liquidity (point-in-time, weekly Friday grid
    plus a daily nowcast point). 'zscore' keeps its frontend key but is the GLI 0-100 index
    (mean 50, sd 20 of detrended liquidity growth); 'yoy' is the YoY % of the USD GL proxy level;
    'regime' is one of Howell's four phases (Rebound/Calm/Speculation/Turbulence)."""
    full = _hw.history()
    by = {r["date"]: i for i, r in enumerate(full)}
    yoy_full = []
    for i, r in enumerate(full):
        if i >= 52 and r.get("gl_proxy_bn") and full[i - 52].get("gl_proxy_bn"):
            yoy_full.append({"ts": r["date"], "value": round(100 * (r["gl_proxy_bn"] / full[i - 52]["gl_proxy_bn"] - 1), 2)})
    rows = _hw_weekly(days)
    cut = rows[0]["date"] if rows else "0000"
    ob = lambda key: [{"ts": r["date"], "value": r[key]} for r in rows if r.get(key) is not None]  # noqa: E731
    comp = _hw.compute()
    ph = comp["phase"]
    phases = [{"ts": r["date"], "phase": r["phase"]} for r in rows if r.get("phase")]
    try:
        import howell_validate
        validation = howell_validate.run()
    except Exception as exc:  # noqa: BLE001
        validation = {"error": str(exc)}
    cur_yoy = yoy_full[-1]["value"] if yoy_full else None
    return {
        "composite": ob("gli"),
        "smoothed":  ob("gli_s"),
        "yoy":       [o for o in yoy_full if o["ts"] >= cut],
        "zscore":    ob("gli"),
        "fed_liq":   ob("fed_liq_bn"),
        "gl_proxy_bn": ob("gl_proxy_bn"),
        "phase_history": phases,
        "regime": ph["name"],
        "phase": ph,
        "current_yoy": cur_yoy,
        "gli": comp["gli"],
        "fed_liquidity": comp["fed_liq"],
        "move": comp["move"],
        "cycle_clock": comp["cycle_clock"],
        "stale_inputs": comp.get("stale_inputs"),
        "validation": validation,
        "method": ("Howell-style proxy: Fed Liquidity (WRESCRT-TGA-RRP-currency) + ECB/BoJ/PBoC/BoE in USD "
                   "+ UST collateral, x a MOVE-driven multiplier; momentum normalised to GLI 0-100. "
                   "Every input enters from its release date. Phase = GLI level vs 50 and 13-week direction. "
                   "Tracking against Howell's published numbers is in 'validation'."),
        "btc":  _macro_obs("BTC-USD", days),
        "spx":  _macro_obs("SPX", days),
        "gold": _macro_obs("GOLD", days),
    }


def build_liq_subindex(name: str, days: int) -> dict:
    """Sub-panels of the Liquidity tab.
    cb      : central-bank liquidity in USD (Fed LIQUIDITY + ECB + BoJ + PBoC + BoE monetary bases, daily FX)
    private  : private credit block (MMF + CP + SRF + OFR repo outstanding); diagnostic, not in the GL proxy
    xborder  : kept as the file/key name for the frontend; now the DEBT / LIQUIDITY panel (BIS claims are
               display-only inside 'components'). TIC was dropped (stale since Dec 2025)."""
    rows = _hw_weekly(days)
    if name == "cb":
        series = [(r["date"], r["cb_usd_bn"]) for r in rows if r.get("cb_usd_bn") is not None]
        legs = {"Fed Liquidity": "fed_liq_bn", "ECB": "leg_ECB", "BoJ": "leg_BoJ", "PBoC": "leg_PBoC", "BoE": "leg_BoE"}
        components = {lbl: [{"ts": r["date"], "value": r[k]} for r in rows if r.get(k) is not None]
                      for lbl, k in legs.items()}
        component_names = {"Fed Liquidity": "Fed Liquidity (RB credit - TGA - RRP - currency)",
                           "ECB": "ECB monetary base (EUR to USD)", "BoJ": "BoJ assets (JPY to USD)",
                           "PBoC": "PBoC reserve money (CNY to USD; IFS, stale)",
                           "BoE": "BoE reserve money (GBP to USD; IFS, stale)"}
        weight = None
    elif name == "private":
        s = _liq.compute_private_liquidity()
        series = _liq_filter_days(s, days)
        s_all = s
        ids = ["MMMFFAQ027S", "COMPOUT", "RPONTSYD"]
        components = {sid: _macro_obs(sid, days) for sid in ids}
        component_names = {"MMMFFAQ027S": "MMF Total Assets (Z.1, lagged)", "COMPOUT": "Commercial Paper",
                           "RPONTSYD": "SRF Usage (a Fed source of funds)"}
        weight = None
        latest_val = s_all[-1][1] if s_all else None
        return {"name": name, "weight": weight, "series": _liq_to_obs(series),
                "latest_value_b": round(latest_val, 1) if latest_val is not None else None,
                "components": components, "component_names": component_names,
                "note": "Private credit block: MMF + CP + SRF + OFR repo outstanding. No M2, debt stocks or RRP."}
    else:
        full = _hw.history()
        gl = {r["date"]: r["gl_proxy_bn"] for r in full if r.get("gl_proxy_bn")}
        ratio = _liq.compute_debt_liquidity_ratio(gl)
        z = _liq.compute_debt_liquidity_z(ratio)
        series = _liq_filter_days(ratio, days)
        latest_val = ratio[-1][1] if ratio else None
        bis = _liq_filter_days(_safe_xborder(), days)
        return {"name": name, "weight": None, "series": _liq_to_obs(series),
                "latest_value_b": None, "latest_ratio": latest_val,
                "components": {"debt_liquidity_z": _liq_to_obs(_liq_filter_days(z, days)),
                               "BIS": _liq_to_obs(bis)},
                "component_names": {"debt_liquidity_z": "Debt/liquidity 5y z-score",
                                    "BIS": "BIS LBS USD claims (display only, 120-day lag)"},
                "note": ("Z.1 debt / GL proxy. Howell's 2x / 2.2x / 1.8x levels do not transfer to this smaller proxy; "
                         "read the z-score. Above 0 = more debt per unit of liquidity (stress-prone).")}
    filtered = _liq_filter_days(series, days) if name != "cb" else series
    latest_val = series[-1][1] if series else None
    return {"name": name, "weight": weight,
            "series": _liq_to_obs(filtered),
            "latest_value_b": round(latest_val, 1) if latest_val is not None else None,
            "components": components, "component_names": component_names}


def _safe_xborder():
    try:
        return _liq.compute_xborder_liquidity()
    except Exception:  # noqa: BLE001
        return []


def build_liq_quality(days: int) -> dict:
    def _latest(obs):
        return obs[-1]["value"] if obs else None
    term_premium = _macro_obs("THREEFYTP10", days)
    hy_oas = _macro_obs("BAMLH0A0HYM2", days)
    move = _macro_obs("MOVE", days)
    dxy = _macro_obs("DXY", days)
    offshore = _liq_to_obs(_liq_filter_days(_liq.compute_offshore_spread(), days))
    return {"series": {
        "term_premium":    {"data": term_premium, "label": "Term Premium (10Y Kim-Wright, FRED THREEFYTP10)", "units": "%", "latest": _latest(term_premium)},
        "dxy":             {"data": dxy, "label": "DXY", "units": "Index", "latest": _latest(dxy)},
        "move":            {"data": move, "label": "MOVE Index", "units": "Index", "latest": _latest(move)},
        "hy_oas":          {"data": hy_oas, "label": "HY OAS (ICE BofA)", "units": "%", "latest": _latest(hy_oas)},
        "offshore_spread": {"data": offshore, "label": "Offshore $ Spread (OBFR−SOFR)", "units": "bps", "latest": _latest(offshore)},
    }}
