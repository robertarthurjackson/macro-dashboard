"""Liquidity inputs that are NOT part of the Howell GLI engine (howell_liquidity.py).

The Global Liquidity headline, phases, central-bank legs, Fed Liquidity and the MOVE multiplier all come from
howell_liquidity.py (weekly, point-in-time). This module keeps the DB-driven side blocks, rebuilt per
research/liquidity_audit.md:

  compute_private_liquidity()      private credit block: MMF assets + commercial paper + SRF + OFR repo
                                   outstanding. No M2, no bank-loan / Z.1 / ASTDSL debt stocks, and ON RRP is
                                   NOT added (it is a drain; it sits inside Fed Liquidity as a deduction).
  compute_debt_liquidity_ratio()   Z.1 debt / Global Liquidity proxy: debt is the burden liquidity must refinance.
  compute_xborder_liquidity()      BIS LBS USD claims, display only (TIC dropped: its file ended Dec 2025;
                                   stress_holdings uses SLT for foreign Treasury holdings).
  compute_offshore_spread()        OBFR - SOFR.

Release lags: every input is stamped at its real publication date (see RELEASE_LAG_DAYS) before forward-filling,
so no value is visible before it was published. Quarterly series in the DB are stamped at period START,
so the quarterly lags below include ~91 days for the quarter itself.

All public functions return list[tuple[str, float]] -> (YYYY-MM-DD, value).
"""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from typing import Optional

import database as db

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

logger = logging.getLogger(__name__)

# Days from the DB timestamp to the date the value could first be known.
RELEASE_LAG_DAYS = {
    "COMPOUT": 3,               # weekly, Fed CP release
    "RPONTSYD": 1,              # NY Fed daily ops, posted next morning
    "OFR_REPO": 2,              # OFR STFM, ~2 business days
    "MMMFFAQ027S": 91 + 70,     # Z.1 quarterly, stamped at quarter start: quarter + ~70 days
    "BOGZ1FL892090005Q": 91 + 70,
    "BIS_LBS": 91 + 120,        # BIS LBS, ~4 months after quarter end
    "OBFR": 1, "SOFR": 1,
}


def _lagged(rows: list[tuple[str, float]], lag_days: int) -> list[tuple[str, float]]:
    """Re-stamp observations at their release date (ts + lag)."""
    return [((date.fromisoformat(t) + timedelta(days=lag_days)).isoformat(), v) for t, v in rows]


def z_score_rolling(
    values: list[tuple[str, float]],
    window_days: int = 1825,
) -> list[tuple[str, float]]:
    """Rolling z-score: (x - mean_window) / std_window for each observation.

    window_days — lookback in calendar days (default 1825 = 5 years).
    Points where the window is too small to be meaningful (< 2 non-null obs)
    are dropped rather than returned with NaN. Returns dates sorted ascending.
    """
    if not values:
        return []
    out: list[tuple[str, float]] = []
    for i, (ts, val) in enumerate(values):
        cutoff = _days_back(ts, window_days)
        window = [v for t, v in values[:i + 1] if t >= cutoff]
        n = len(window)
        if n < 2:
            continue
        mean = sum(window) / n
        variance = sum((v - mean) ** 2 for v in window) / (n - 1)
        std = math.sqrt(variance)
        if std == 0:
            out.append((ts, 0.0))
        else:
            out.append((ts, (val - mean) / std))
    return out



def forward_fill_to_daily(
    observations: list[tuple[str, float]],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> list[tuple[str, float]]:
    """Forward-fill sparse observations onto a daily date grid.

    Takes a sparse series (weekly, monthly, quarterly) and carries each value
    forward until the next observation or end_date. Returns one entry per
    calendar day with a non-null value.

    start_date / end_date: YYYY-MM-DD strings (defaults: series extent).
    """
    if not observations:
        return []
    obs_sorted = sorted(observations)
    sd = start_date or obs_sorted[0][0]
    ed = end_date or date.today().isoformat()

    out: list[tuple[str, float]] = []
    current_date = date.fromisoformat(sd)
    end = date.fromisoformat(ed)
    obs_idx = 0
    last_val: Optional[float] = None

    # Advance to first available observation on or before start
    for i, (ts, val) in enumerate(obs_sorted):
        if ts <= sd:
            last_val = val
            obs_idx = i + 1
        else:
            break

    while current_date <= end:
        ts = current_date.isoformat()
        # Advance observations
        while obs_idx < len(obs_sorted) and obs_sorted[obs_idx][0] <= ts:
            last_val = obs_sorted[obs_idx][1]
            obs_idx += 1
        if last_val is not None:
            out.append((ts, last_val))
        current_date += timedelta(days=1)
    return out



def compute_private_liquidity(
    start_date: Optional[str] = "2015-01-01",
) -> list[tuple[str, float]]:
    """Private credit block, USD billions: MMF assets + commercial paper + SRF usage + OFR repo outstanding.

    Removed vs the old build (audit section 3.2): M2SL ("this is not M2"), TOTLL, ASTDSL and BOGZ1FL892090005Q
    (debt stocks, now the numerator of compute_debt_liquidity_ratio), and ON RRP (added with the wrong sign).
    Repo is OFR total repo outstanding (DVP + GCF + tri-party total volume), not overnight volume.
    SRF usage stays: it is a Fed source of funds in Howell's Fed Liquidity.
    Every component is release-lagged. Note MMF assets still contain some RRP/repo exposure; this block is a
    diagnostic and does not enter the Howell GL proxy.
    """
    sd = start_date or "2000-01-01"
    ed = date.today().isoformat()

    def comp(sid, scale=1.0):
        rows = [(t, v * scale) for t, v in _get_series_tuples(sid)]
        return _dict_from_ff(forward_fill_to_daily(_lagged(rows, RELEASE_LAG_DAYS[sid]), sd, ed))

    mmf = comp("MMMFFAQ027S", 1 / 1000.0)   # $M -> $B, quarterly
    cp = comp("COMPOUT")                     # $B weekly
    srf = comp("RPONTSYD")                   # $B daily
    try:
        import ofr_client
        repo_rows = ofr_client.get_repo_total_outstanding(start_date=sd)
        repo = _dict_from_ff(forward_fill_to_daily(_lagged(repo_rows, RELEASE_LAG_DAYS["OFR_REPO"]), sd, ed))
    except Exception as exc:  # noqa: BLE001
        logger.warning("OFR repo load failed: %s", exc)
        repo = {}

    all_dates = sorted(set(mmf) | set(cp) | set(srf) | set(repo))
    out: list[tuple[str, float]] = []
    for ts in all_dates:
        total = (mmf.get(ts) or 0) + (cp.get(ts) or 0) + (srf.get(ts) or 0) + (repo.get(ts) or 0)
        if total > 0:
            out.append((ts, round(total, 2)))
    return out


def compute_debt_liquidity_ratio(gl_proxy_bn: dict[str, float]) -> list[tuple[str, float]]:
    """Debt / liquidity ratio (Howell: mean-reverting, ~2x equilibrium, >2.2x stress, <1.8x bubble).

    Numerator: Z.1 BOGZ1FL892090005Q ($M -> $B, quarterly, released ~70 days after quarter end).
    ASTDSL (debt securities) and TOTLL (bank loans) are subsets of it, so adding them would double count.
    Denominator: the Global Liquidity USD proxy from howell_liquidity (weekly, {date: $bn}).
    The proxy covers central banks + UST collateral x multiplier, a smaller pool than Howell's ~$196trn, so the
    ABSOLUTE level is not comparable with his 2x; use the 5-year z-score (compute_debt_liquidity_z).
    """
    debt = [(t, v / 1000.0) for t, v in _get_series_tuples("BOGZ1FL892090005Q")]
    if not debt or not gl_proxy_bn:
        return []
    debt_ff = _dict_from_ff(forward_fill_to_daily(_lagged(debt, RELEASE_LAG_DAYS["BOGZ1FL892090005Q"]),
                                                  min(gl_proxy_bn), max(gl_proxy_bn)))
    out = []
    for ts in sorted(gl_proxy_bn):
        d, g = debt_ff.get(ts), gl_proxy_bn[ts]
        if d and g:
            out.append((ts, round(d / g, 3)))
    return out


def compute_debt_liquidity_z(ratio: list[tuple[str, float]], window: int = 260) -> list[tuple[str, float]]:
    """Trailing 5-year (260-week) z-score of the weekly ratio; needs >= 104 weeks."""
    out = []
    for i, (ts, v) in enumerate(ratio):
        w = [x for _, x in ratio[max(0, i - window + 1): i + 1]]
        if len(w) < 104:
            continue
        m = sum(w) / len(w)
        sdv = math.sqrt(sum((x - m) ** 2 for x in w) / len(w))
        if sdv > 0:
            out.append((ts, round((v - m) / sdv, 3)))
    return out


def compute_xborder_liquidity(
    start_date: Optional[str] = "2000-01-01",
) -> list[tuple[str, float]]:
    """BIS LBS cross-border USD claims (USD billions), release-lagged ~4 months. Display only.

    TIC was dropped: mfhhis01.txt ended Dec 2025 and had been forward-filled for a year, and a stock of foreign
    holdings is not a liquidity flow. Foreign Treasury holdings live on the Stress tab (SLT).
    """
    import bis_client
    sd = start_date or "2000-01-01"
    ed = date.today().isoformat()
    bis_rows = bis_client.get_lbs_total_claims(refresh=False)
    if not bis_rows:
        logger.warning("compute_xborder_liquidity: BIS LBS data not in cache; run backfill first")
        return []
    bis_daily = _dict_from_ff(forward_fill_to_daily(_lagged(bis_rows, RELEASE_LAG_DAYS["BIS_LBS"]), sd, ed))
    return [(ts, round(v, 2)) for ts, v in sorted(bis_daily.items()) if v > 0]


def compute_offshore_spread(
    start_date: Optional[str] = "2018-01-01",
) -> list[tuple[str, float]]:
    """OBFR − SOFR spread (basis points), winsorized at ±100bps.

    OBFR = Overnight Bank Funding Rate (includes offshore Eurodollar segment).
    SOFR = Secured Overnight Financing Rate (pure onshore repo collateral).
    Positive spread → offshore dollar funding more expensive than onshore.

    Clipped to [−100bps, +100bps] per §4 Opus decision 3 (2026-06-19):
    the Sept 2019 SOFR spike produced −300bps; capping preserves directional
    signal without that event dominating downstream z-scores.

    Returns (YYYY-MM-DD, spread_bps). SOFR starts 2018-04-03; overlap from then.
    """
    obfr = _get_series_tuples("OBFR")   # % daily
    sofr = _get_series_tuples("SOFR")   # % daily
    sofr_d = {t: v for t, v in sofr}
    out: list[tuple[str, float]] = []
    sd = start_date or "2000-01-01"
    for ts, obfr_val in obfr:
        if ts < sd:
            continue
        sofr_val = sofr_d.get(ts)
        if sofr_val is None:
            continue
        spread_bps = round((obfr_val - sofr_val) * 100, 1)
        # Winsorize: cap at ±100bps (§4 Opus decision 3)
        spread_bps = max(-100.0, min(100.0, spread_bps))
        out.append(((date.fromisoformat(ts) + timedelta(days=RELEASE_LAG_DAYS["OBFR"])).isoformat(), spread_bps))
    return sorted(out)



# ══════════════════════════════════════════════════════════════════════════════
# Private helpers
# ══════════════════════════════════════════════════════════════════════════════

def _get_series_tuples(series_id: str) -> list[tuple[str, float]]:
    """Fetch from DB as (date, value) tuples sorted ascending."""
    rows = db.get_macro_series(series_id)
    return [(r["ts"], r["value"]) for r in rows]


def _ff_daily(
    series_id: str,
    start_date: str,
    end_date: str,
) -> dict[str, float]:
    rows = _get_series_tuples(series_id)
    return _dict_from_ff(forward_fill_to_daily(rows, start_date, end_date))


def _ff_daily_scaled(
    series_id: str,
    start_date: str,
    end_date: str,
    scale: float = 1.0,
) -> dict[str, float]:
    rows = [(t, v * scale) for t, v in _get_series_tuples(series_id)]
    return _dict_from_ff(forward_fill_to_daily(rows, start_date, end_date))


def _dict_from_ff(ff: list[tuple[str, float]]) -> dict[str, float]:
    return {t: v for t, v in ff}


def _ofr_repo_daily(start_date: str, end_date: str) -> dict[str, float]:
    """Load OFR repo gross outstanding from cache (no live fetch here)."""
    try:
        import ofr_client
        rows = ofr_client.get_repo_total_outstanding(start_date=start_date)
        return _dict_from_ff(forward_fill_to_daily(rows, start_date, end_date))
    except Exception as exc:
        logger.warning("OFR repo load failed: %s", exc)
        return {}




def _days_back(ts: str, days: int) -> str:
    """Return ISO date string `days` calendar days before `ts`."""
    return (date.fromisoformat(ts) - timedelta(days=days)).isoformat()
