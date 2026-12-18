"""Macro data collection — pulls economic indicators from FRED into SQLite.

Two entry points:
- backfill_macro_all(years=10)  → fetch full history for every indicator
- collect_macro_latest()         → fetch only new observations since last stored

Computed series (spreads, real yields) are derived in the API layer from raw
inputs; they are NOT stored separately to avoid double-bookkeeping.
"""

from __future__ import annotations

import csv
import io
import logging
from datetime import date, timedelta
from typing import Optional

import requests
import yfinance as yf

import database as db
import fred_client

logger = logging.getLogger(__name__)

_STOOQ_URL = "https://stooq.com/q/d/l/"
_STOOQ_TIMEOUT = 15  # seconds


def _stooq_fetch(ticker: str, start: str) -> list[tuple[str, float]]:
    """Pull daily closes from Stooq's CSV endpoint.

    Stooq returns plain CSV: Date,Open,High,Low,Close,Volume. Used for series
    not on FRED and not on Yahoo Finance — e.g. China 10Y bond yield (10cny.b).
    No API key required.
    """
    try:
        r = requests.get(
            _STOOQ_URL,
            params={"s": ticker, "i": "d"},
            headers={"User-Agent": "vol-dashboard/1.0"},
            timeout=_STOOQ_TIMEOUT,
        )
        r.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Stooq fetch failed for %s: %s", ticker, exc)
        return []
    text = r.text.strip()
    # Stooq returns "No data" (sometimes with surrounding whitespace) for bad tickers
    if not text or text.lower().startswith("no data"):
        logger.warning("Stooq returned no data for %s — verify ticker", ticker)
        return []
    out: list[tuple[str, float]] = []
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        ds = row.get("Date") or ""
        if ds < start:
            continue
        try:
            close = float(row.get("Close") or "")
        except (TypeError, ValueError):
            continue
        if close != close:  # NaN
            continue
        out.append((ds, close))
    return out


_CNBC_BARS_URL = ("https://ts-api.cnbc.com/harmony/app/bars/{sym}/1D/"
                  "{start}000000/{end}000000/adjusted/EST5EDT.json")


def _cnbc_fetch(symbol: str, start: str) -> list[tuple[str, float]]:
    """Daily closes from CNBC's public chart API (no key). Used for European
    10Y yields, which FRED only carries as OECD monthly averages (~6w lag);
    CNBC monthly means track the OECD series within a few bp."""
    url = _CNBC_BARS_URL.format(sym=symbol, start=start.replace("-", ""),
                                end=(date.today() + timedelta(days=1)).strftime("%Y%m%d"))
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        bars = r.json()["barData"]["priceBars"]
    except Exception as exc:
        logger.warning("CNBC fetch failed for %s: %s", symbol, exc)
        return []
    out: dict[str, float] = {}
    for b in bars:
        t = b.get("tradeTime") or ""
        try:
            out[f"{t[:4]}-{t[4:6]}-{t[6:8]}"] = float(b["close"])
        except (TypeError, ValueError, KeyError):
            continue
    return sorted(out.items())


def _yf_fetch(ticker: str, start: str) -> list[tuple[str, float]]:
    """Pull daily closes from Yahoo Finance for non-FRED macro instruments.

    Returns (YYYY-MM-DD, close) tuples. Used for ICE DXY, MOVE, anything that
    isn't free on FRED. Stays inside the existing yfinance integration so we
    don't add a new dependency.
    """
    try:
        df = yf.Ticker(ticker).history(start=start, auto_adjust=False)
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", ticker, exc)
        return []
    if df is None or df.empty:
        return []
    out: list[tuple[str, float]] = []
    for ts, row in df.iterrows():
        try:
            close = float(row.get("Close"))
        except (TypeError, ValueError):
            continue
        if close != close:  # NaN check without importing math
            continue
        out.append((ts.strftime("%Y-%m-%d"), close))
    return out


_SPDR_ARCHIVE_URL = "https://api.spdrgoldshares.com/api/v1/historical-archive"
_IBIT_HOLDINGS_URL = ("https://www.ishares.com/us/products/333011/"
                      "ishares-bitcoin-trust-etf/latest-holdings.csv")
_ISSUER_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def _spdr_gld_tonnes(start: str) -> list[tuple[str, float]]:
    """Daily tonnes of gold held in the GLD trust, from SPDR's official
    historical-archive API (XLSX, full history since Nov 2004).

    Tonnes-in-trust changes only on creations/redemptions, so its delta is the
    western gold ETF flow, independent of price. The whole archive is fetched
    each run (~540KB); rows at or before `start` are dropped and the DB layer
    dedups the rest.
    """
    import datetime as _dt
    import openpyxl
    try:
        r = requests.get(_SPDR_ARCHIVE_URL,
                         params={"product": "gld", "exchange": "NYSE", "lang": "en"},
                         timeout=60, headers=_ISSUER_HEADERS)
        r.raise_for_status()
        wb = openpyxl.load_workbook(io.BytesIO(r.content), read_only=True)
        ws = wb["US GLD Historical Archive"]
    except Exception as exc:
        logger.warning("SPDR GLD archive fetch failed: %s", exc)
        return []
    out: list[tuple[str, float]] = []
    in_data = False
    for row in ws.iter_rows(values_only=True):
        if not in_data:
            in_data = row and row[0] == "Date"
            continue
        try:
            ts = _dt.datetime.strptime(str(row[0]), "%d-%b-%Y").date().isoformat()
            tonnes = float(row[9])
        except (TypeError, ValueError, IndexError):
            continue
        if ts > start:
            out.append((ts, round(tonnes, 2)))
    return out


_NYFED_HLW_URL = ("https://www.newyorkfed.org/medialibrary/media/research/"
                  "economists/williams/data/Holston_Laubach_Williams_current_estimates.xlsx")


def _nyfed_hlw_rstar(start: str) -> list[tuple[str, float]]:
    """US natural rate of interest (r*) from the NY Fed's official
    Holston-Laubach-Williams estimates (quarterly XLSX, 1961→present).

    Sheet 'HLW Estimates': col A is the quarter start date, col K the US r*.
    Published quarterly with a lag; estimates carry ~±1pp standard errors —
    treat as a model anchor, not an observable.
    """
    import datetime as _dt
    import openpyxl
    try:
        r = requests.get(_NYFED_HLW_URL, timeout=60, headers=_ISSUER_HEADERS)
        r.raise_for_status()
        wb = openpyxl.load_workbook(io.BytesIO(r.content), read_only=True)
        ws = wb["HLW Estimates"]
    except Exception as exc:
        logger.warning("NY Fed HLW fetch failed: %s", exc)
        return []
    out: list[tuple[str, float]] = []
    for row in ws.iter_rows(values_only=True):
        try:
            ts = row[0].date().isoformat() if isinstance(row[0], _dt.datetime) else None
            val = float(row[10])
        except (TypeError, ValueError, IndexError):
            continue
        if ts and ts > start:
            out.append((ts, round(val, 2)))
    return out


_DEBT_PENNY_URL = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
                   "/v2/accounting/od/debt_to_penny")


def _treasury_debt_penny(start: str) -> list[tuple[str, float]]:
    """Total public debt outstanding, daily, from Treasury's Debt to the Penny
    API (no key required). Stored in $B. FRED's GFDEBTN carries the same
    number but lags ~2 quarters; this is the live series.
    """
    try:
        r = requests.get(_DEBT_PENNY_URL, timeout=60, headers=_ISSUER_HEADERS, params={
            "fields": "record_date,tot_pub_debt_out_amt",
            "filter": f"record_date:gte:{start}",
            "sort": "record_date",
            "page[size]": "10000",
        })
        r.raise_for_status()
        data = r.json().get("data", [])
    except Exception as exc:
        logger.warning("Debt to the Penny fetch failed: %s", exc)
        return []
    out: list[tuple[str, float]] = []
    for row in data:
        try:
            out.append((row["record_date"],
                        round(float(row["tot_pub_debt_out_amt"]) / 1e9, 1)))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _ibit_btc_holdings() -> list[tuple[str, float]]:
    """BTC held in the IBIT trust, from iShares' latest-holdings CSV.

    The file carries its own as-of date ('Fund Holdings as of,"Aug 28, 2026"'),
    so weekend/holiday runs re-report the last trading day and dedup in the DB.
    No history endpoint exists — the series accumulates one point per trading
    day from first collection (2026-08-28).
    """
    import datetime as _dt
    try:
        r = requests.get(_IBIT_HOLDINGS_URL, timeout=30, headers=_ISSUER_HEADERS)
        r.raise_for_status()
        lines = r.text.splitlines()
        asof = None
        for row in csv.reader(lines[:8]):
            if row and row[0].strip().lower().startswith("fund holdings as of"):
                asof = _dt.datetime.strptime(row[1].strip(), "%b %d, %Y").date().isoformat()
                break
        for row in csv.reader(lines):
            if row and row[0].strip('"') == "BTC":
                qty = float(row[7].replace(",", ""))
                return [(asof, round(qty, 2))] if asof else []
    except Exception as exc:
        logger.warning("IBIT holdings fetch failed: %s", exc)
    return []


# ── Central-bank statistics APIs (no key) ─────────────────────────────────────
# Replacements for OECD MEI monetary aggregates on FRED, which stopped updating
# (MABMM301* series end 2018-2023). Values are stored in billions of the
# native currency so the overview shows e.g. "€17.65T" rather than raw units.

_ECB_URL = "https://data-api.ecb.europa.eu/service/data/{flow}/{key}"
_BOJ_URL = "https://www.stat-search.boj.or.jp/api/v1/getDataCode"
_BOE_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"


def _month_start(period: str) -> str:
    """'2026-08' / '202608' / '2026-Q3' → first day of that period."""
    p = period.replace("-", "")
    if "Q" in p:
        y, q = p.split("Q")
        return f"{y}-{(int(q) - 1) * 3 + 1:02d}-01"
    return f"{p[:4]}-{p[4:6]}-01"


def _ecb_fetch(arg: str, start: str) -> list[tuple[str, float]]:
    """ECB Data Portal SDMX CSV. arg = 'FLOW/KEY[*scale]', e.g.
    'BSI/M.U2.Y.V.M30.X.1.U2.2300.Z01.E*0.001' (M3, EUR m → EUR bn)."""
    path, _, scale = arg.partition("*")
    flow, _, key = path.partition("/")
    mult = float(scale) if scale else 1.0
    try:
        r = requests.get(_ECB_URL.format(flow=flow, key=key), timeout=60,
                         headers={"Accept": "text/csv"},
                         params={"format": "csvdata", "detail": "dataonly",
                                 "startPeriod": start[:7]})
        r.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("ECB fetch failed for %s: %s", arg, exc)
        return []
    out: list[tuple[str, float]] = []
    for row in csv.DictReader(io.StringIO(r.text)):
        try:
            out.append((_month_start(row["TIME_PERIOD"]),
                        round(float(row["OBS_VALUE"]) * mult, 4)))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _boj_fetch(arg: str, start: str) -> list[tuple[str, float]]:
    """Bank of Japan time-series API. arg = 'DB/CODE[*scale]', e.g.
    'MD02/MAM1XAM3M3MO*0.1' (M3 avg outstanding SA, 100m JPY → JPY bn)."""
    path, _, scale = arg.partition("*")
    dbname, _, code = path.partition("/")
    mult = float(scale) if scale else 1.0
    try:
        r = requests.get(_BOJ_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"},
                         params={"format": "json", "lang": "en", "db": dbname,
                                 "code": code, "startDate": start[:7].replace("-", "")})
        r.raise_for_status()
        vals = r.json()["RESULTSET"][0]["VALUES"]
    except Exception as exc:
        logger.warning("BoJ fetch failed for %s: %s", arg, exc)
        return []
    out: list[tuple[str, float]] = []
    for ds, v in zip(vals.get("SURVEY_DATES", []), vals.get("VALUES", [])):
        if v is None:
            continue
        try:
            out.append((_month_start(str(ds)), round(float(v) * mult, 4)))
        except (TypeError, ValueError):
            continue
    return out


def _boe_fetch(arg: str, start: str) -> list[tuple[str, float]]:
    """Bank of England IADB CSV. arg = 'CODE[*scale]'. Monthly series are
    dated month-end by the BoE; stored at month start like FRED monthlies."""
    from datetime import datetime as _dtm
    code, _, scale = arg.partition("*")
    mult = float(scale) if scale else 1.0
    d0 = max(start, "1963-01-01")
    try:
        r = requests.get(_BOE_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"},
                         params={"csv.x": "yes", "SeriesCodes": code, "CSVF": "TN",
                                 "UsingCodes": "Y", "VPD": "Y", "VFD": "N",
                                 "Datefrom": _dtm.strptime(d0, "%Y-%m-%d").strftime("%d/%b/%Y"),
                                 "Dateto": "now"})
        r.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("BoE fetch failed for %s: %s", arg, exc)
        return []
    if not r.text.startswith("DATE"):
        logger.warning("BoE returned non-CSV for %s: %s", arg, r.text[:120])
        return []
    out: list[tuple[str, float]] = []
    for row in csv.DictReader(io.StringIO(r.text)):
        try:
            d = _dtm.strptime(row["DATE"], "%d %b %Y").date()
            out.append((d.replace(day=1).isoformat(), round(float(row[code]) * mult, 4)))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _fred_any(series_id: str, start: str) -> list[tuple[str, float]]:
    """FRED via the API when a key is configured, else the public fredgraph CSV."""
    try:
        return fred_client.get_series(series_id, start_date=start)
    except RuntimeError:
        pass
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", timeout=60,
                         params={"id": series_id, "cosd": start},
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("fredgraph fetch failed for %s: %s", series_id, exc)
        return []
    out: list[tuple[str, float]] = []
    for row in list(csv.reader(io.StringIO(r.text)))[1:]:
        try:
            out.append((row[0], float(row[1])))
        except (IndexError, ValueError):
            continue
    return out


# Discontinued FRED/OECD series whose history is spliced in front of the live
# replacement: {new_id: (old_fred_id, scale to the new units)}. The old points
# before the new series starts are prepended only if the two overlap and their
# levels agree within _SPLICE_TOL (same aggregate, different publisher); the
# old segment is then ratio-adjusted at the join so there is no step.
_SPLICE: dict[str, tuple[str, float]] = {
    "EZ_M3": ("MABMM301EZQ189S", 1e-9),
    "JP_M3": ("MABMM301JPM189S", 1e-9),
    "UK_M3": ("MABMM301GBQ189S", 1e-9),
    "EURIBOR3M": ("IR3TIB01EZM156N", 1.0),
}
_SPLICE_TOL = 0.03


def _splice_old_history(sid: str, rows: list[tuple[str, float]],
                        start: str) -> list[tuple[str, float]]:
    old_id, scale = _SPLICE[sid]
    if not rows:
        return rows
    first_new = rows[0][0]
    if start >= first_new:
        return rows  # caller did not ask for anything before the live series
    old = [(d, v * scale) for d, v in _fred_any(old_id, start)]
    new_by_date = dict(rows)
    overlap = [(d, v, new_by_date[d]) for d, v in old if d in new_by_date and v]
    if not overlap:
        logger.info("Splice %s←%s: no overlap, not spliced", sid, old_id)
        return rows
    d0, ov, nv = overlap[0]
    ratio = nv / ov
    if abs(ratio - 1) > _SPLICE_TOL:
        logger.info("Splice %s←%s: levels differ (%.3f at %s), not spliced",
                    sid, old_id, ratio, d0)
        return rows
    head = [(d, round(v * ratio, 4)) for d, v in old if d < first_new]
    logger.info("Splice %s←%s: +%d old points (ratio %.4f at %s)",
                sid, old_id, len(head), ratio, d0)
    return head + rows


def _unpack_source(entry: tuple) -> tuple[str, str]:
    """Return (source_type, source_arg). source_type is 'fred', 'yfinance', 'spdrgold', 'ibitcsv', 'stooq', 'cnbc', 'ecb', 'boj' or 'boe'."""
    if len(entry) <= 5:
        return ("fred", entry[0])
    src = entry[5] or "fred"
    if src.startswith("yf:"):
        return ("yfinance", src[3:])
    if src == "spdrgold":
        return ("spdrgold", entry[0])
    if src == "nyfedhlw":
        return ("nyfedhlw", entry[0])
    if src == "debtpenny":
        return ("debtpenny", entry[0])
    if src == "ibitcsv":
        return ("ibitcsv", entry[0])
    if src.startswith("stooq:"):
        return ("stooq", src[6:])
    if src.startswith("cnbc:"):
        return ("cnbc", src[5:])
    for prefix in ("ecb", "boj", "boe"):
        if src.startswith(prefix + ":"):
            return (prefix, src[len(prefix) + 1:])
    return ("fred", entry[0])


# ── Indicator catalog ─────────────────────────────────────────────────────────
# (series_id, display_name, category, units, frequency)
# Series IDs are FRED unless flagged otherwise in source kwarg.

MACRO_SERIES: list[tuple[str, str, str, str, str]] = [
    # US Rates — Treasury yield curve + policy rates
    ("SOFR",     "SOFR",                    "US Rates",    "%",   "daily"),
    ("IORB",     "IORB",                    "US Rates",    "%",   "daily"),
    ("DFF",      "Fed Funds",               "US Rates",    "%",   "daily"),
    ("DGS3MO",   "3M T-Bill",               "US Rates",    "%",   "daily"),
    ("DGS1",     "1Y UST",                  "US Rates",    "%",   "daily"),
    ("DGS2",     "2Y UST",                  "US Rates",    "%",   "daily"),
    ("DGS3",     "3Y UST",                  "US Rates",    "%",   "daily"),
    ("DGS5",     "5Y UST",                  "US Rates",    "%",   "daily"),
    ("DGS7",     "7Y UST",                  "US Rates",    "%",   "daily"),
    ("DGS10",    "10Y UST",                 "US Rates",    "%",   "daily"),
    ("DGS30",    "30Y UST",                 "US Rates",    "%",   "daily"),

    # Global & Spreads
    ("IRLTLT01JPM156N", "Japan 10Y",        "Global & Spreads","%",   "monthly"),
    ("IRLTLT01DEM156N", "Germany 10Y",      "Global & Spreads","%",   "monthly"),
    ("IRLTLT01FRM156N", "France 10Y",       "Global & Spreads","%",   "monthly"),
    ("IRLTLT01GBM156N", "UK 10Y",           "Global & Spreads","%",   "monthly"),
    # Daily FR/DE 10Y (CNBC, from 1994/1990); the OECD monthlies above lag ~6w
    ("FR10Y_D",  "France 10Y (daily)",      "Global & Spreads","%",   "daily", "cnbc:FR10Y"),
    ("DE10Y_D",  "Germany 10Y (daily)",     "Global & Spreads","%",   "daily", "cnbc:DE10Y"),
    ("DFII10",   "Real Yield 10Y",          "Global & Spreads","%",   "daily"),

    # FX & Dollar — ICE DXY comes from yfinance (FRED only has trade-weighted index)
    ("DXY",      "DXY",                     "FX & Dollar", "Index","daily", "yf:DX-Y.NYB"),
    ("DEXJPUS",  "USDJPY",                  "FX & Dollar", "FX",  "daily"),
    ("DEXUSEU",  "EURUSD",                  "FX & Dollar", "FX",  "daily"),
    ("DEXUSUK",  "GBPUSD",                  "FX & Dollar", "FX",  "daily"),
    ("DEXCHUS",  "USDCNY (onshore, H.10)",                  "FX & Dollar", "FX",  "daily"),
    ("DEXSZUS",  "USDCHF",                  "FX & Dollar", "FX",  "daily"),

    # Commodities & Vol
    ("DCOILBRENTEU", "Brent Oil",           "Commodities & Vol", "USD","daily"),
    ("DCOILWTICO", "WTI Oil",               "Commodities & Vol", "USD","daily"),
    ("DHHNGSP",  "Natural Gas",             "Commodities & Vol", "USD","daily"),
    ("PCOPPUSDM","Copper",                  "Commodities & Vol", "USD","monthly"),
    ("GOLD",     "Gold (XAU)",              "Commodities & Vol", "USD","daily", "yf:GC=F"),
    ("MOVE",     "MOVE Index",              "Commodities & Vol", "Index","daily","yf:^MOVE"),

    # Equities (SPX is below with the liquidity overlays, also category Equities)
    ("NDX",      "Nasdaq 100",              "Equities",     "Index","daily", "yf:^NDX"),
    ("RUT",      "Russell 2000",            "Equities",     "Index","daily", "yf:^RUT"),
    ("DJI",      "Dow Jones Industrials",   "Equities",     "Index","daily", "yf:^DJI"),

    # Money & Credit
    ("M2SL",     "M2 Money Supply",         "Money & Credit","$B", "weekly"),
    ("WALCL",    "Fed Balance Sheet",       "Money & Credit","$M", "weekly"),
    ("WDTGAL",   "TGA",                     "Money & Credit","$M", "weekly"),
    ("WRESBAL",  "Bank Reserves",           "Money & Credit","$M", "weekly"),
    # Howell Fed Liquidity inputs (H.4.1): RB credit - TGA - reverse repos - currency (+ deferred-asset add-back)
    ("WRESCRT",  "Reserve Bank Credit",     "Money & Credit","$M", "weekly"),
    ("WTREGEN",  "TGA (week avg)",          "Money & Credit","$M", "weekly"),
    ("WLRRAL",   "Reverse Repos (all)",     "Money & Credit","$M", "weekly"),
    ("WCURCIR",  "Currency in Circulation", "Money & Credit","$M", "weekly"),
    ("RESPPLLOPNWW", "Fed Deferred Asset (op. losses)", "Money & Credit","$M", "weekly"),
    ("RRPONTSYD","RRP Usage",               "Money & Credit","$B", "daily"),
    ("RPONTSYD", "SRF Usage",               "Money & Credit","$B", "daily"),
    ("BAMLH0A0HYM2", "HY Credit Spread",    "Money & Credit","%",  "daily"),

    # Reserve adequacy denominators (used to compute Reserves/GDP and Ample Reserves)
    ("TLAACBW027SBOG", "Total Bank Assets", "Reserve Adequacy", "$B", "weekly"),
    ("GDP",      "Nominal GDP",             "Reserve Adequacy", "$B", "quarterly"),

    # Inflation
    # CPI indexes are NSA (CPIAUCNS/CPILFENS): BLS quotes headline 12-month
    # changes from the NSA series, so YoY here matches the reported prints.
    # Core PCE stays SA (PCEPILFE) — BEA reports PCE inflation from SA data.
    ("CPIAUCNS", "CPI",                     "Inflation",   "Index","monthly"),
    ("PCEPILFE", "Core PCE",                "Inflation",   "Index","monthly"),
    ("CPILFENS", "Core CPI",                "Inflation",   "Index","monthly"),  # raw index; YoY surfaced as core_cpi_yoy
    ("PCETRIM12M159SFRBDAL", "Trimmed Mean PCE (YoY)", "Inflation", "%", "monthly"),  # Dallas Fed — already YoY

    # Inflation Forwards — market-derived breakeven and forward inflation expectations
    ("T5YIFR",   "5y5y Forward Inflation",  "Inflation Forwards", "%", "daily"),
    ("T5YIE",    "5Y Breakeven Inflation",  "Inflation Forwards", "%", "daily"),
    ("T10YIE",   "10Y Breakeven Inflation", "Inflation Forwards", "%", "daily"),
    ("T30YIEM",  "30Y Breakeven Inflation", "Inflation Forwards", "%", "monthly"),

    # ── Liquidity Framework additions (Phase 1) ───────────────────────────────

    # Central Bank Liquidity — additional CB balance sheets (§4.1)
    ("ECBASSETSW",       "ECB Total Assets (gross, EUR mn despite FRED unit label)", "CB Liquidity", "EUR mn",  "weekly"),
    ("JPNASSETS",        "BoJ Total Assets",          "CB Liquidity", "$M",  "monthly"),
    # Note: BoE (BOENABASSETSW) and PBoC (CHCBBSNAV) do not exist on FRED —
    # deferred to Opus for replacement ticker research.

    # Bank Credit — US and foreign M3/credit (§4.2.1)
    ("BUSLOANS",         "C&I Loans",                 "Bank Credit",  "$B",  "monthly"),
    ("TOTLL",            "Total Bank Loans",          "Bank Credit",  "$B",  "weekly"),
    ("H8B1023NCBCMG",   "Commercial Bank Credit",    "Bank Credit",  "$B",  "weekly"),
    # Foreign broad money. The OECD MEI M3 series on FRED (MABMM301*) stopped
    # updating in 2018-2023, so these come straight from the central banks,
    # in billions of local currency, with the OECD history spliced in front
    # where it predates the central-bank series (see _SPLICE).
    # China M3 (MABMM301CNM189S, OECD) ended 2018-12 and was dropped: nothing
    # used it, and no free keyless source for current China M2 exists (NBS is
    # behind a WAF, PBoC English tables stop at 2025, IMF MFS omits China).
    ("EZ_M3",            "Euro Area M3 (ECB)",       "Bank Credit",  "€B",  "monthly",
     "ecb:BSI/M.U2.Y.V.M30.X.1.U2.2300.Z01.E*0.001"),
    ("JP_M3",            "Japan M3 (BoJ)",           "Bank Credit",  "¥B",  "monthly",
     "boj:MD02/MAM1XAM3M3MO*0.1"),
    # BoE's UK estimate of the euro-area M3 definition (not UK M4); this is
    # what the OECD series carried.
    ("UK_M3",            "UK M3 (BoE, EMU basis)",   "Bank Credit",  "£B",  "monthly",
     "boe:LPMVWYZ*0.001"),

    # Shadow Banking US (§4.2.2)
    ("MMMFFAQ027S",      "MMF Total Assets",          "Shadow Banking","$B", "quarterly"),
    ("COMPOUT",          "Commercial Paper Outstandg","Shadow Banking","$B", "weekly"),
    # Replaces MABMM301USA189S (OECD, annual, ended 2022), which was really US
    # broad money and duplicated M2SL; the Fed's monetary base is what the
    # label promised. Levels differ (~$5T vs ~$21T), so no splice.
    ("BOGMBASE",         "US Monetary Base",          "Shadow Banking","$B", "monthly"),
    # FINRECEIVABLES does not exist on FRED — deferred to Opus.
    # GSE total liabilities — BOGZ1FL403190005Q exists but ends 2024-Q2 and
    # appears to be GSE misc liabilities (~$98B) rather than total credit-market
    # liabilities; ASTDSL (Agency+GSE-backed debt securities outstanding) is a
    # better proxy for GSE balance sheet exposure (~$66T notional, all sectors).
    ("ASTDSL",           "All-Sector Debt Securities (ASTDSL; not liquidity)","Shadow Banking","$M","quarterly"),

    # ── Liquidity Framework additions (Phase 2) ───────────────────────────────

    # Z.1 Flow of Funds via FRED (§4.2.3)
    # TCMDO: Total Credit Market Debt Outstanding, all sectors (Z.1 L.2 table).
    # Units: millions of USD, quarterly. Latest: 2026-Q1 ~$115.5T.
    ("TCMDO",            "Total Credit Market Debt",  "Z.1 Flow of Funds","$M","quarterly"),
    # BOGZ1FL892090005Q: all-sectors credit market instruments outstanding (Z.1).
    # A broader aggregate than TCMDO (~$167T latest), includes financial sectors.
    ("BOGZ1FL892090005Q","All-Sector Credit Instruments","Z.1 Flow of Funds","$M","quarterly"),
    # BOGZ1FL403065005Q: GSE total financial assets (Z.1 L.121 table).
    # Units: millions of USD, quarterly. ~$7.7T latest (Fannie/Freddie/FHLBs).
    ("BOGZ1FL403065005Q","GSE Total Financial Assets", "Z.1 Flow of Funds","$M","quarterly"),
    # BOGZ1FL664090005Q: securities broker-dealer total financial assets (Z.1 L.130).
    # Units: millions of USD, quarterly. ~$6.7T latest.
    ("BOGZ1FL664090005Q","Broker-Dealer Total Assets", "Z.1 Flow of Funds","$M","quarterly"),

    # Offshore $ rate spread inputs (§4.3 computed series, Phase 2)
    # SOFR is already in "US Rates". OBFR is the Overnight Bank Funding Rate
    # (published by NY Fed; includes Eurodollar/offshore segment).
    # Spread OBFR - SOFR = offshore premium over pure US secured rate.
    # Note: OBFR starts 2016-03-01 (SOFR starts 2018-04-03); overlap from SOFR start.
    ("OBFR",             "Overnight Bank Funding Rate","Cross-Border",  "%",  "daily"),
    # 3M Euribor, monthly average, from the ECB (FM dataset). Replaces the OECD
    # copy IR3TIB01EZM156N, which stopped at 2026-01 (identical values).
    # Used as the EUR-denominated funding rate in the cross-border spread.
    ("EURIBOR3M",        "Euro Area 3M Euribor",      "Cross-Border",  "%",  "monthly",
     "ecb:FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"),
    # IR3TIB01USM156N: US 3M interbank / money market rate (OECD). Monthly.
    # Pairing with EUR rate gives cross-currency funding spread.
    ("IR3TIB01USM156N",  "US 3M Interbank Rate",      "Cross-Border",  "%",  "monthly"),

    # Cross-Border Flows (§4.3)
    ("RBUSBIS",          "Real Broad Dollar Index",   "Cross-Border",  "Index","monthly"),

    # Quality Overlays (§4.4)
    ("THREEFYTP10",      "Term Premium 10Y (Kim-Wright)",    "Quality Overlays","%", "daily"),

    # Liquidity Overlays — price overlays for the composite chart (§4.5)
    ("BTC-USD",  "Bitcoin",                           "Commodities & Vol", "USD","daily","yf:BTC-USD"),
    ("SPX",      "S&P 500",                           "Equities",          "Index","daily","yf:^GSPC"),

    # Debasement Watch — western-bid detectors (ETF creations/redemptions),
    # measured in metal/coins held in trust (price-independent, issuer-official).
    # GLD: full daily history since 2004 from SPDR's archive API.
    # IBIT: iShares publishes only current holdings (with as-of date), so the
    # series accumulates one point per trading day from 2026-08-28; its flow
    # series (ibit_flow_4w) populates ~4 weeks after that.
    ("GLD_TONNES", "Gold in GLD Trust", "Debasement Watch", "tonnes", "daily", "spdrgold"),
    ("IBIT_BTC",   "BTC in IBIT Trust", "Debasement Watch", "BTC",    "daily", "ibitcsv"),

    # Neutral rate — NY Fed Holston-Laubach-Williams US r* (quarterly model
    # estimate, ±1pp standard errors). Market-implied and stance versions are
    # computed series (rstar_market, policy_gap).
    ("RSTAR_HLW",  "R-star (HLW, NY Fed)", "US Rates", "%", "quarterly", "nyfedhlw"),

    # Fiscal — Gromen "true interest expense" inputs (NIPA quarterly, SAAR $B).
    # True IE = interest + SS + Medicare + Medicaid + VA, vs tax receipts
    # (W006 excludes payroll contributions; W780 is the payroll leg for the
    # symmetric/net version). Medicaid here is the NIPA benefits series, which
    # runs close to the federal share of program cost.
    ("A091RC1Q027SBEA", "Interest Expense",         "Fiscal", "$B", "quarterly"),
    ("W006RC1Q027SBEA", "Federal Tax Receipts",     "Fiscal", "$B", "quarterly"),
    ("W823RC1Q027SBEA", "Social Security Benefits", "Fiscal", "$B", "quarterly"),
    ("W824RC1Q027SBEA", "Medicare Benefits",        "Fiscal", "$B", "quarterly"),
    ("W729RC1Q027SBEA", "Medicaid Benefits",        "Fiscal", "$B", "quarterly"),
    ("W826RC1Q027SBEA", "Veterans Benefits",        "Fiscal", "$B", "quarterly"),
    ("W780RC1Q027SBEA", "Payroll Tax Receipts",     "Fiscal", "$B", "quarterly"),
    # GFDEBTN (quarterly, ~2q lag) is kept only for avg_debt_rate, where it must
    # align with quarterly NIPA interest; DEBT_PENNY is the live daily number.
    ("GFDEBTN",         "Gross Federal Debt (qtly)","Fiscal", "$M", "quarterly"),
    ("DEBT_PENNY",      "Gross Federal Debt",       "Fiscal", "$B", "daily", "debtpenny"),
]


def _seed_metadata() -> None:
    """Ensure every catalog entry has a row in macro_metadata."""
    for entry in MACRO_SERIES:
        sid, name, cat, units, freq = entry[:5]
        src_type, _ = _unpack_source(entry)
        db.upsert_macro_metadata(sid, name, cat, units, freq, source=src_type)


def _fetch_series(entry: tuple, start: str, end: Optional[str] = None) -> list[tuple[str, float]]:
    """Dispatch fetch by source (FRED, yfinance, or Stooq)."""
    src_type, src_arg = _unpack_source(entry)
    if src_type == "yfinance":
        return _yf_fetch(src_arg, start)
    if src_type == "spdrgold":
        return _spdr_gld_tonnes(start)
    if src_type == "nyfedhlw":
        return _nyfed_hlw_rstar(start)
    if src_type == "debtpenny":
        return _treasury_debt_penny(start)
    if src_type == "ibitcsv":
        return _ibit_btc_holdings()
    if src_type == "stooq":
        return _stooq_fetch(src_arg, start)
    if src_type == "cnbc":
        return _cnbc_fetch(src_arg, start)
    if src_type in ("ecb", "boj", "boe"):
        fetch = {"ecb": _ecb_fetch, "boj": _boj_fetch, "boe": _boe_fetch}[src_type]
        rows = fetch(src_arg, start)
        if entry[0] in _SPLICE:
            rows = _splice_old_history(entry[0], rows, start)
        return rows
    rows = fred_client.get_series(src_arg, start_date=start, end_date=end)
    if entry[0] in TAIL_FILL and end is None:
        rows = _tail_fill(entry[0], rows)
    return rows


# ── Tail fill ───────────────────────────────────────────────────────────────
# FRED republishes these market prices days to weeks late (H.10 FX weekly,
# EIA spot ~1w, IMF copper monthly). Keep FRED's long history and extend it
# past FRED's last date with Yahoo daily closes, scaled so the join is
# seamless (spot vs futures basis). Each build refetches from scratch, so
# FRED's official prints replace the filled days as soon as FRED catches up.
TAIL_FILL = {
    "DEXJPUS": "JPY=X", "DEXUSEU": "EURUSD=X", "DEXUSUK": "GBPUSD=X",
    "DEXCHUS": "CNY=X", "DEXSZUS": "CHF=X",
    "DCOILBRENTEU": "BZ=F", "DCOILWTICO": "CL=F", "DHHNGSP": "NG=F",
    "PCOPPUSDM": "HG=F",
}


def _tail_fill(sid: str, rows: list[tuple[str, float]]) -> list[tuple[str, float]]:
    if not rows:
        return rows
    last_ts, last_val = rows[-1]
    look = (date.fromisoformat(last_ts) - timedelta(days=45)).isoformat()
    yrows = _yf_fetch(TAIL_FILL[sid], look)
    if not yrows:
        return rows
    ymap = dict(yrows)
    if sid == "PCOPPUSDM":   # monthly average print → anchor to that month's mean
        month = [v for t, v in yrows if t[:7] == last_ts[:7]]
        anchor = sum(month) / len(month) if month else None
    else:
        anchor = ymap.get(last_ts) or next((v for t, v in reversed(yrows) if t <= last_ts), None)
    if not anchor:
        return rows
    k = last_val / anchor
    tail = [(t, round(v * k, 4)) for t, v in yrows if t > last_ts]
    if tail:
        logger.info("Tail-filled %s with %d %s days after %s (scale %.4f)",
                    sid, len(tail), TAIL_FILL[sid], last_ts, k)
    return rows + tail


def backfill_macro_all(years: int = 10) -> dict[str, int]:
    """Fetch up to `years` of history for every indicator.

    Returns {series_id: rows_inserted}. Idempotent — existing rows are skipped
    via INSERT OR IGNORE in the DB layer.
    """
    _seed_metadata()
    start = (date.today() - timedelta(days=int(years * 365.25))).isoformat()
    results: dict[str, int] = {}
    for entry in MACRO_SERIES:
        sid, name = entry[0], entry[1]
        try:
            rows = _fetch_series(entry, start)
            n = db.insert_macro_observations(sid, rows)
            results[sid] = n
            logger.info("Macro backfill %s (%s): %d new rows", sid, name, n)
        except Exception as exc:
            logger.warning("Macro backfill %s failed: %s", sid, exc)
            results[sid] = 0
    return results


def collect_macro_latest() -> dict[str, int]:
    """Daily delta pull: fetch observations newer than what's in the DB."""
    _seed_metadata()
    today = date.today().isoformat()
    results: dict[str, int] = {}
    for entry in MACRO_SERIES:
        sid, name = entry[0], entry[1]
        latest = db.get_latest_macro_value(sid)
        start = latest["ts"] if latest else (date.today() - timedelta(days=365)).isoformat()
        try:
            rows = _fetch_series(entry, start, today)
            n = db.insert_macro_observations(sid, rows)
            results[sid] = n
            if n:
                logger.info("Macro update %s (%s): %d new rows", sid, name, n)
        except Exception as exc:
            logger.warning("Macro update %s failed: %s", sid, exc)
            results[sid] = 0
    return results


def has_minimum_history(min_per_series: int = 30) -> bool:
    """True if the daily benchmark series (DGS10) has enough rows to imply a
    prior full backfill ran. Monthly series in the catalog only accumulate ~120
    rows over 10 years, so per-series thresholds don't generalize; gating on the
    most-populated daily series is a good proxy.
    """
    return db.count_macro_observations("DGS10") >= min_per_series


# ── Computed series (derived at read time, not stored) ────────────────────────

def get_computed_series(name: str, days: Optional[int] = None) -> list[dict]:
    """Resolve derived indicators by combining stored series at read time."""
    name = name.lower()
    if name == "2s10s":
        return _spread("DGS10", "DGS2", days)
    if name == "5s30s":
        return _spread("DGS30", "DGS5", days)
    if name == "sofr_iorb":
        return _spread("SOFR", "IORB", days)
    if name == "fr_de_10y":
        return _spliced_spread(("FR10Y_D", "DE10Y_D"),
                               ("IRLTLT01FRM156N", "IRLTLT01DEM156N"), days)
    if name == "reserves_gdp":
        return _reserves_over_denom("GDP", days)
    if name == "ample_reserves":
        return _ample_reserves(days)
    if name == "cpi_yoy":
        return _yoy_change("CPIAUCNS", days)
    if name == "pce_yoy":
        return _yoy_change("PCEPILFE", days)
    if name == "core_cpi_yoy":
        return _yoy_change("CPILFENS", days)
    if name == "walcl_13w":   # id kept for the frontend; now Fed LIQUIDITY (Howell), not the gross balance sheet
        return _trailing_change("FED_LIQ", days, target=91, lo=84, hi=98, annualize=True)
    if name == "gld_flow_4w":
        return _trailing_change("GLD_TONNES", days, target=28, lo=24, hi=35)
    if name == "ibit_flow_4w":
        return _trailing_change("IBIT_BTC", days, target=28, lo=24, hi=35)
    if name == "rstar_market":
        return _rstar_market(days)
    if name == "policy_gap":
        return _policy_gap(days)
    if name == "rv10y_20d":
        return _rv10y_20d(days)
    if name == "walcl_accel":
        return _walcl_accel(days)
    if name in ("true_ie_gross", "true_ie_net", "interest_pct_rev", "avg_debt_rate"):
        return _fiscal_series(name, days)
    if name in ("srf_turn", "srf_stress"):
        return _srf_split(name, days)
    raise ValueError(f"Unknown computed series: {name}")


def _srf_split(name: str, days: Optional[int]) -> list[dict]:
    """Decompose SRF usage (RPONTSYD) by calendar rule.

    - srf_turn:   usage within ±2 business days of a month-end — dealers
      shrinking balance sheets for statement dates. Expected; its growth
      across turns is a slow thinning-cushion signal.
    - srf_stress: usage on all other days. Normal is zero; any material
      lift here is the genuine funding-stress signal. Mid-month tax dates
      deliberately land here (Sep 2019 broke on the 16th-17th).

    Both series keep the full date axis (zeros where the other side holds
    the value) so they overlay cleanly on one chart.
    """
    from datetime import date as _date
    rows = db.get_macro_series("RPONTSYD", days)

    def _last_bday_of_month(y: int, m: int) -> _date:
        d = _date(y, 12, 31) if m == 12 else _date(y, m + 1, 1) - timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d

    def _bday_dist(a: _date, b: _date) -> int:
        if a > b:
            a, b = b, a
        n, d = 0, a
        while d < b:
            d += timedelta(days=1)
            if d.weekday() < 5:
                n += 1
        return n

    out: list[dict] = []
    for r in rows:
        d = _date.fromisoformat(r["ts"])
        prev_y, prev_m = (d.year, d.month - 1) if d.month > 1 else (d.year - 1, 12)
        is_turn = (_bday_dist(d, _last_bday_of_month(d.year, d.month)) <= 2
                   or _bday_dist(d, _last_bday_of_month(prev_y, prev_m)) <= 2)
        keep = is_turn if name == "srf_turn" else not is_turn
        out.append({"ts": r["ts"], "value": r["value"] if keep else 0.0})
    return out


# Gromen "true interest expense" components (interest + entitlement benefits)
_TRUE_IE_COMPONENTS = ("A091RC1Q027SBEA", "W823RC1Q027SBEA", "W824RC1Q027SBEA",
                       "W729RC1Q027SBEA", "W826RC1Q027SBEA")


def _fiscal_series(name: str, days: Optional[int]) -> list[dict]:
    """Fiscal ratios on the quarterly NIPA axis.

    - true_ie_gross:   (interest + SS + Medicare + Medicaid + VA) / tax receipts, %
                       — Gromen's headline construction: entitlement outlays in,
                       the payroll taxes that fund them excluded from receipts.
    - true_ie_net:     same numerator minus payroll contributions, / tax receipts
                       — the symmetric version that survives the accounting critique.
    - interest_pct_rev: bond interest alone / tax receipts, %
    - avg_debt_rate:   interest expense / gross federal debt, % — the implied
                       average coupon; its gap to the 10Y is the rollover ratchet.
    """
    tax = db.get_macro_series("W006RC1Q027SBEA")
    comps = {sid: {r["ts"]: r["value"] for r in db.get_macro_series(sid)}
             for sid in _TRUE_IE_COMPONENTS}
    payroll = {r["ts"]: r["value"] for r in db.get_macro_series("W780RC1Q027SBEA")}
    debt = {r["ts"]: r["value"] for r in db.get_macro_series("GFDEBTN")}
    out: list[dict] = []
    for r in tax:
        ts, rev = r["ts"], r["value"]
        if not rev:
            continue
        if name == "interest_pct_rev":
            v = comps["A091RC1Q027SBEA"].get(ts)
            val = v / rev * 100.0 if v is not None else None
        elif name == "avg_debt_rate":
            v, d = comps["A091RC1Q027SBEA"].get(ts), debt.get(ts)
            val = v / (d / 1000.0) * 100.0 if v is not None and d else None
        else:
            vals = [comps[sid].get(ts) for sid in _TRUE_IE_COMPONENTS]
            if any(v is None for v in vals):
                continue
            total = sum(vals)
            if name == "true_ie_net":
                p = payroll.get(ts)
                if p is None:
                    continue
                total -= p
            val = total / rev * 100.0
        if val is not None:
            out.append({"ts": ts, "value": round(val, 1)})
    if days is not None and out:
        from datetime import date as _date
        cutoff = (_date.today() - timedelta(days=int(days))).isoformat()
        out = [o for o in out if o["ts"] >= cutoff]
    return out


def _rv10y_20d(days: Optional[int]) -> list[dict]:
    """Realized volatility of the 10Y yield: rolling 20-obs stdev of daily
    yield changes in bp, annualized (×√252) to bp/yr so it plots on the same
    axis as MOVE. The MOVE − realized gap is the rates VRP: persistently
    negative (realized above implied) is the "MOVE is suppressed" narrative
    showing up as evidence.
    """
    import math
    import statistics
    rows = db.get_macro_series("DGS10")
    if len(rows) < 25:
        return []
    diffs = [(rows[i]["ts"], (rows[i]["value"] - rows[i - 1]["value"]) * 100.0)
             for i in range(1, len(rows))]
    out: list[dict] = []
    for i in range(20, len(diffs) + 1):
        window = [d[1] for d in diffs[i - 20:i]]
        out.append({"ts": diffs[i - 1][0],
                    "value": round(statistics.pstdev(window) * math.sqrt(252), 1)})
    if days is not None and out:
        from datetime import date as _date
        cutoff = (_date.today() - timedelta(days=int(days))).isoformat()
        out = [o for o in out if o["ts"] >= cutoff]
    return out


def _walcl_accel(days: Optional[int]) -> list[dict]:
    """Acceleration of the Fed balance sheet: 13-week annualized growth now
    minus the same measure ~13 weeks ago, in percentage points. Positive and
    rising = the throttle hand is actively opening, not just open.
    """
    base = _trailing_change("FED_LIQ", None, target=91, lo=84, hi=98, annualize=True)
    from datetime import date as _date
    out: list[dict] = []
    for i, r in enumerate(base):
        cur_dt = _date.fromisoformat(r["ts"])
        prior = None
        best_err = None
        for j in range(i - 1, -1, -1):
            gap = (cur_dt - _date.fromisoformat(base[j]["ts"])).days
            if gap < 84:
                continue
            if gap > 98:
                break
            err = abs(gap - 91)
            if best_err is None or err < best_err:
                best_err, prior = err, base[j]
        if prior is None:
            continue
        out.append({"ts": r["ts"], "value": round(r["value"] - prior["value"], 2)})
    if days is not None and out:
        cutoff = (_date.today() - timedelta(days=int(days))).isoformat()
        out = [o for o in out if o["ts"] >= cutoff]
    return out


# ── Velocity board — how fast is each instrument moving vs its own history ────

# (series_id, display name, change units: 'bp' = absolute yield/spread change,
#  '%' = percent price change)
_VELOCITY_INSTRUMENTS: list[tuple[str, str, str]] = [
    ("DGS10",        "10Y UST",            "bp"),
    ("2s10s",        "2s10s Spread",       "bp"),
    ("DFII10",       "Real 10Y (TIPS)",    "bp"),
    ("T5YIFR",       "5y5y Fwd Inflation", "bp"),
    ("BAMLH0A0HYM2", "HY Credit Spread",   "bp"),
    ("sofr_iorb",    "SOFR − IORB",        "bp"),
    ("DXY",          "Dollar (DXY)",       "%"),
    ("GOLD",         "Gold",               "%"),
    ("BTC-USD",      "Bitcoin",            "%"),
]


def get_velocity_board() -> list[dict]:
    """1-week and 1-month changes for key daily instruments, z-scored against
    ~5 years of that instrument's own same-length changes.

    Windows are in trading-day observations (5 and 21). Scale is robust
    (median / 1.4826×MAD, not stdev) so one violent quarter doesn't stretch
    the yardstick exactly when it needs to stay rigid.
    """
    import statistics
    out: list[dict] = []
    for sid, name, unit in _VELOCITY_INSTRUMENTS:
        if sid in ("2s10s", "sofr_iorb"):
            rows = get_computed_series(sid, days=None)
        else:
            rows = db.get_macro_series(sid)
        rows = rows[-1300:]  # ~5y of trading days
        vals = [r["value"] for r in rows]
        if len(vals) < 200:
            continue
        entry: dict = {"sid": sid, "name": name, "unit": unit, "asof": rows[-1]["ts"]}
        for label, k in (("1w", 5), ("1m", 21)):
            if unit == "%":
                chgs = [(vals[i] / vals[i - k] - 1.0) * 100.0
                        for i in range(k, len(vals)) if vals[i - k]]
            else:
                # 2s10s / sofr_iorb are already stored in bp; yields are in %
                scale = 1.0 if sid in ("2s10s", "sofr_iorb") else 100.0
                chgs = [(vals[i] - vals[i - k]) * scale for i in range(k, len(vals))]
            if len(chgs) < 100:
                continue
            cur = chgs[-1]
            med = statistics.median(chgs)
            mad = statistics.median(abs(c - med) for c in chgs) * 1.4826
            entry[f"chg_{label}"] = round(cur, 2)
            entry[f"z_{label}"] = round((cur - med) / mad, 2) if mad > 1e-9 else 0.0
        out.append(entry)
    return out


def _rstar_market(days: Optional[int]) -> list[dict]:
    """Market-implied long-run real rate: 5y5y forward nominal minus 5y5y
    forward inflation, daily.

    5y5y nominal forward ≈ 2×10Y − 5Y (par-yield approximation); inflation leg
    is T5YIFR. Contains term premium, so it sits structurally above model r* —
    read its *changes* and its spread vs HLW, not its level as "the" r*.
    """
    y10 = {r["ts"]: r["value"] for r in db.get_macro_series("DGS10", days)}
    y5 = {r["ts"]: r["value"] for r in db.get_macro_series("DGS5", days)}
    out: list[dict] = []
    for r in db.get_macro_series("T5YIFR", days):
        ts = r["ts"]
        if ts in y10 and ts in y5:
            fwd = 2.0 * y10[ts] - y5[ts]
            out.append({"ts": ts, "value": round(fwd - r["value"], 2)})
    return out


def _policy_gap(days: Optional[int]) -> list[dict]:
    """Policy stance vs the neutral rate: (fed funds − core PCE YoY) − HLW r*.

    Positive = restrictive, negative = accommodative. Monthly core PCE YoY and
    quarterly r* are forward-filled onto the daily fed-funds axis, so the line
    steps at data releases; that is the honest cadence of the inputs.
    """
    from datetime import date as _date
    infl = _yoy_change("PCEPILFE", None)
    rstar = db.get_macro_series("RSTAR_HLW")
    if not infl or not rstar:
        return []
    out: list[dict] = []
    ii = ri = 0
    last_infl = last_rstar = None
    for r in db.get_macro_series("DFF", days):
        ts = r["ts"]
        while ii < len(infl) and infl[ii]["ts"] <= ts:
            last_infl = infl[ii]["value"]; ii += 1
        while ri < len(rstar) and rstar[ri]["ts"] <= ts:
            last_rstar = rstar[ri]["value"]; ri += 1
        if last_infl is None or last_rstar is None:
            continue
        out.append({"ts": ts, "value": round(r["value"] - last_infl - last_rstar, 2)})
    return out


def fed_liquidity_rows(release_lag_days: int = 1) -> list[dict]:
    """Howell Fed Liquidity ($M) = WRESCRT - WTREGEN - WLRRAL - WCURCIR - RESPPLLOPNWW (deferred asset is
    negative, so subtracting it adds the losses back). Stamped at the H.4.1 release date (Wed ref + 1 day),
    so nothing is visible before it was published. ON RRP is a drain here (inside WLRRAL), never added."""
    from datetime import date as _date
    ser = {sid: {r["ts"]: r["value"] for r in db.get_macro_series(sid)}
           for sid in ("WRESCRT", "WTREGEN", "WLRRAL", "WCURCIR")}
    loss = sorted((r["ts"], r["value"]) for r in db.get_macro_series("RESPPLLOPNWW"))
    out, k, last_loss = [], 0, 0.0
    for ts in sorted(ser["WRESCRT"]):
        if not all(ts in ser[x] for x in ("WTREGEN", "WLRRAL", "WCURCIR")):
            continue
        while k < len(loss) and loss[k][0] <= ts:
            last_loss = loss[k][1]
            k += 1
        v = ser["WRESCRT"][ts] - ser["WTREGEN"][ts] - ser["WLRRAL"][ts] - ser["WCURCIR"][ts] - last_loss
        rel = (_date.fromisoformat(ts) + timedelta(days=release_lag_days)).isoformat()
        out.append({"ts": rel, "value": v})
    return out


def _trailing_change(series_id: str, days: Optional[int], target: int,
                     lo: int, hi: int, annualize: bool = False) -> list[dict]:
    """Trailing percent change over ~`target` days (prior obs closest to target
    within [lo, hi] days back), optionally annualized. Powers the Debasement
    Watch series: WALCL 13-week annualized growth and 4-week ETF share flows.
    """
    rows = fed_liquidity_rows() if series_id == "FED_LIQ" else db.get_macro_series(series_id)
    if len(rows) < 2:
        return []
    from datetime import date as _date
    out: list[dict] = []
    for i, r in enumerate(rows):
        cur_dt = _date.fromisoformat(r["ts"])
        prior = None
        best_err = None
        gap_used = None
        for j in range(i - 1, -1, -1):
            gap = (cur_dt - _date.fromisoformat(rows[j]["ts"])).days
            if gap < lo:
                continue
            if gap > hi:
                break
            err = abs(gap - target)
            if best_err is None or err < best_err:
                best_err, prior, gap_used = err, rows[j], gap
        if not prior or prior["value"] == 0:
            continue
        chg = (r["value"] / prior["value"] - 1.0) * 100.0
        if annualize:
            chg *= 365.0 / gap_used
        out.append({"ts": r["ts"], "value": round(chg, 2)})
    if days is not None and out:
        cutoff = (_date.today() - timedelta(days=int(days))).isoformat()
        out = [o for o in out if o["ts"] >= cutoff]
    return out


def _yoy_change(series_id: str, days: Optional[int]) -> list[dict]:
    """Year-over-year percent change for an index series (CPI, PCE, etc).

    Standard headline-inflation formulation: (level_t / level_{t-12mo} - 1) × 100.
    For each observation we pick the prior observation closest to 365 days back,
    accepting only gaps in [350, 380] days — the indexes are monthly, so this
    locks onto the same month 12 prints ago, and skips the point entirely if
    that month is missing rather than compute an 11- or 13-month change.
    """
    rows = db.get_macro_series(series_id)
    if len(rows) < 12:
        return []
    from datetime import date as _date
    out: list[dict] = []
    for i, r in enumerate(rows):
        cur_dt = _date.fromisoformat(r["ts"])
        prior = None
        best_err = None
        for j in range(i - 1, -1, -1):
            gap = (cur_dt - _date.fromisoformat(rows[j]["ts"])).days
            if gap < 350:
                continue
            if gap > 380:
                break
            err = abs(gap - 365)
            if best_err is None or err < best_err:
                best_err, prior = err, rows[j]
        if not prior or prior["value"] == 0:
            continue
        yoy = (r["value"] / prior["value"] - 1.0) * 100.0
        out.append({"ts": r["ts"], "value": round(yoy, 2)})
    # Apply days window after computing (so we have enough lookback)
    if days is not None and out:
        cutoff = (_date.today() - timedelta(days=int(days))).isoformat()
        out = [o for o in out if o["ts"] >= cutoff]
    return out


def _spread(long_id: str, short_id: str, days: Optional[int]) -> list[dict]:
    """Return the long − short spread aligned by date."""
    long_rows = {r["ts"]: r["value"] for r in db.get_macro_series(long_id, days)}
    short_rows = db.get_macro_series(short_id, days)
    out: list[dict] = []
    for r in short_rows:
        ts = r["ts"]
        if ts in long_rows:
            out.append({"ts": ts, "value": round((long_rows[ts] - r["value"]) * 100, 1)})  # bps
    return out


def _spliced_spread(daily: tuple[str, str], monthly: tuple[str, str],
                    days: Optional[int]) -> list[dict]:
    """Daily spread, extended back with the monthly spread before the daily
    history starts (or used alone if the daily fetch failed)."""
    d = _spread(*daily, days)
    m = _spread(*monthly, days)
    if not d:
        return m
    return [r for r in m if r["ts"] < d[0]["ts"]] + d


def _forward_filled(rows: list[dict]) -> dict[str, float]:
    """Return a date→value dict where each key is a string date in YYYY-MM-DD."""
    return {r["ts"]: r["value"] for r in rows}


def _reserves_over_denom(denom_id: str, days: Optional[int]) -> list[dict]:
    """Bank reserves divided by some denominator (GDP or bank assets), as %.

    Anchored on daily RRP date axis (so the chart has daily resolution like the
    Fed-watcher tools), with weekly WRESBAL and quarterly GDP forward-filled.
    WRESBAL=$M; GDP/bank assets=$B; we normalize before dividing.
    """
    daily_axis = db.get_macro_series("RRPONTSYD", days)     # daily $B (anchor)
    reserves   = sorted(db.get_macro_series("WRESBAL"), key=lambda r: r["ts"])
    denom_rows = sorted(db.get_macro_series(denom_id), key=lambda r: r["ts"])
    if not daily_axis or not reserves or not denom_rows:
        return []
    out: list[dict] = []
    ri = di = 0
    last_res = last_denom = None
    for r in daily_axis:
        ts = r["ts"]
        while ri < len(reserves) and reserves[ri]["ts"] <= ts:
            last_res = reserves[ri]["value"]
            ri += 1
        while di < len(denom_rows) and denom_rows[di]["ts"] <= ts:
            last_denom = denom_rows[di]["value"]
            di += 1
        if last_res is None or last_denom is None or last_denom == 0:
            continue
        ratio = (last_res / 1000.0) / last_denom * 100.0
        out.append({"ts": ts, "value": round(ratio, 2)})
    return out


def _ample_reserves(days: Optional[int]) -> list[dict]:
    """(Bank Reserves + ON RRP) / Total Commercial Bank Assets, as percent.

    Anchored on daily RRP so the line shows day-to-day variation (matching
    public Fed-watcher tools). WRESBAL (weekly Wed) and TLAACBW027SBOG
    (weekly) are forward-filled onto the daily RRP axis.

    Units: WRESBAL=$M, RRPONTSYD=$B, TLAACBW027SBOG=$B — normalized to $B.
    Sep 2019 repo spike happened around 8%; Fed considers >~12% "ample".
    """
    rrp        = db.get_macro_series("RRPONTSYD", days)     # daily $B (anchor)
    reserves   = sorted(db.get_macro_series("WRESBAL"), key=lambda r: r["ts"])  # $M weekly
    bank_rows  = sorted(db.get_macro_series("TLAACBW027SBOG"), key=lambda r: r["ts"])  # $B weekly
    if not rrp or not reserves or not bank_rows:
        return []
    out: list[dict] = []
    ri = bi = 0
    last_res = last_bank = None
    for r in rrp:
        ts = r["ts"]
        while ri < len(reserves) and reserves[ri]["ts"] <= ts:
            last_res = reserves[ri]["value"]
            ri += 1
        while bi < len(bank_rows) and bank_rows[bi]["ts"] <= ts:
            last_bank = bank_rows[bi]["value"]
            bi += 1
        if last_res is None or last_bank is None or last_bank == 0:
            continue
        reserves_b = last_res / 1000.0  # $M → $B
        ratio = (reserves_b + r["value"]) / last_bank * 100.0
        out.append({"ts": ts, "value": round(ratio, 2)})
    return out
