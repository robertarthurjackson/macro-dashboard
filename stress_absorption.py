"""Absorption view for the Stress & Auctions tab -> site/data/stress/absorption.json.

Reorganises the tab around three questions about US government debt:

  supply   How much must be absorbed?            (issuance, maturity wall, interest bill)
  demand   Who is absorbing it, how willingly?   (buyer mix, auction quality, dealer load)
  cushion  How much room before the Fed acts?    (reserves, repo pricing, quiet balance-sheet growth)

plus a plain-language list of every indicator beyond its flag threshold and a
cross-country debt / yield table. It describes where things stand; nothing here
is a forecast (research/backtest.json found no predictive power in the scores).

Runs after indicators, leading, auctions, holdings and fiscal, whose JSON it
reads from site/data/stress/. Follows the stress_common contract: a failing
source degrades one block, never the build.
"""
import json
import logging
import statistics
import time
from datetime import date, timedelta

import pandas as pd

from stress_common import DATA_DIR, dump, fred_series, http_get, load_seed, now_iso, save_seed, source

logger = logging.getLogger("stress.absorption")

OUT = "absorption.json"
FISCAL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
IMF_BASE = "https://www.imf.org/external/datamapper/api/v1"
IMF_HEADERS = {"User-Agent": "python-requests/2.32", "Accept": "application/json"}
IMF_CODES = {"US": "USA", "CA": "CAN", "DE": "DEU", "FR": "FRA", "IT": "ITA", "JP": "JPN", "UK": "GBR"}
COUPON_CLASSES = ("Notes", "Bonds", "Treasury Inflation-Protected Securities", "Floating Rate Notes")
ENTITLEMENTS = ("Social Security", "Medicare", "Health", "Veterans Benefits and Services")
BILL_SHARE_MAX = 20               # top of the range TBAC has recommended for the bill share
RG_MARGIN = 0.25                  # pts by which the 10y must exceed nominal growth to count
FLAG_PCT, FLAG_Z = 90, 2          # same "stress zone" rule as indicators.json
EXTREME_PCT, EXTREME_Z = 97.5, 3
AUCTION_N = 10
SECTOR_LABEL = {"foreign": "Foreign investors", "central_bank": "Federal Reserve",
                "banks": "Banks", "other_financial": "Funds, insurers, pensions",
                "households_other": "Households and hedge funds"}

# Plain-language notes for flags: id -> (question, what it is, why it matters).
PLAIN = {
    "real_10y": ("supply", "The yield on 10-year Treasuries after subtracting expected inflation.",
                 "It is the true cost of new government borrowing, and the main headwind for assets that pay no income, such as gold and bitcoin."),
    "term_premium_10y": ("demand", "The extra yield investors demand for holding a 10-year bond instead of rolling short-term bills.",
                         "It is the price of absorption. A high premium means buyers will only take long-dated supply if they are paid more for it."),
    "pd_ust_net": ("demand", "Treasuries sitting on the books of the primary dealers, the banks obliged to bid at every auction.",
                   "Dealers are the buyers of last resort. Full books leave less room to take down the next auctions or to steady the market in a selloff."),
    "dealer_takedown": ("demand", "The share of recent note and bond auctions that primary dealers ended up buying.",
                        "A rising share means end investors are stepping back and dealers are left holding the supply."),
    "cftc_lev_net": ("demand", "Net Treasury futures positions of leveraged funds, the short leg of the basis trade.",
                     "A large short is the mirror of hedge funds owning cash Treasuries with borrowed money."),
    "curve_fit_rmse": ("demand", "How far individual Treasury yields sit from a smooth curve.",
                       "Large gaps mean arbitrage capital is too stretched to keep the market orderly."),
    "move": ("demand", "Expected volatility of Treasury yields, the bond market's VIX.",
             "High bond volatility forces leveraged holders to cut positions and makes auctions harder to place."),
    "hf_repo_borrowing": ("cushion", "Cash that hedge funds borrow overnight against Treasuries, mostly to fund the basis trade "
                          "(own the bond, short the future, with heavy leverage).",
                          "These funds have become a major buyer of Treasuries and depend on cheap overnight funding. If repo gets expensive "
                          "they must sell quickly, which is what forced the Fed in during March 2020. Quarterly data, published with a lag."),
    "sponsored_repo": ("cushion", "Repo borrowing by funds routed through dealers into central clearing.",
                       "It tracks how much leveraged Treasury ownership depends on overnight funding."),
    "hf_leverage": ("cushion", "Gross leverage of the ten largest hedge funds.",
                    "Higher leverage means smaller price moves force selling."),
    "discount_window": ("cushion", "Money banks borrow directly from the Fed's backstop lending window.",
                        "Banks avoid it when market funding is easy, so a rise is an early sign that some banks are short of cash."),
    "srf_usage": ("cushion", "Cash the Fed lends overnight against Treasuries through its Standing Repo Facility.",
                  "Usage outside quarter-ends means private repo has become more expensive than the Fed's ceiling rate."),
    "sofr_iorb": ("cushion", "The overnight repo rate minus the rate the Fed pays banks on reserves.",
                  "When repo trades above what the Fed pays, cash is no longer plentiful at the margin."),
    "sofr_above_iorb": ("cushion", "How many ordinary days the repo rate has printed above the rate the Fed pays on reserves.",
                        "Persistence matters more than any one day: it was near 90% just before the September 2019 repo spike."),
    "sofr_p99_spread": ("cushion", "The gap between the most expensive repo trades and the typical one.",
                        "A wide gap means some borrowers are struggling to find cash."),
    "bill_sofr": ("cushion", "The 1-month Treasury bill yield minus the overnight repo rate.",
                  "With the Fed's reverse-repo pool empty, bills can only be absorbed by pulling cash out of repo, so bills cheapen first."),
    "on_rrp": ("cushion", "Cash parked at the Fed's overnight reverse-repo facility.",
               "This was the spare cash that absorbed Treasury bills in 2023-24. Once it is empty, new supply drains bank reserves instead."),
    "reserves": ("cushion", "Deposits that banks hold at the Fed, the cash that settles payments and funds repo.",
                 "When reserves get scarce, overnight rates jump and the Fed has to add them back."),
    "tga": ("cushion", "The Treasury's cash balance at the Fed.",
            "When it rises, cash leaves the banking system; when it falls, cash returns."),
    "fed_bs_13w": ("cushion", "The three-month change in the Fed's balance sheet.",
                   "Shrinking drains reserves; growing adds them."),
    "fed_swap_lines": ("cushion", "Dollars the Fed lends to foreign central banks.",
                       "Usage means banks abroad cannot get dollars in the market."),
    "fima_repo": ("cushion", "Dollars foreign central banks borrow from the Fed against their Treasuries.",
                  "Usage means official holders need dollars and would otherwise be selling Treasuries."),
    "ccc_oas": ("credit", "The extra yield over Treasuries paid by CCC-rated companies. CCC is the lowest tier of junk bonds, one step above default.",
                "These are the borrowers that most need to refinance debt taken on at near-zero rates. A wide spread means the market is charging them rates many cannot afford."),
    "ccc_hy_ratio": ("credit", "The CCC spread divided by the spread on the whole junk-bond index. CCC is the weakest tier, one step above default.",
                     "A high ratio means the weakest borrowers are being shut out while the average junk borrower still looks fine. "
                     "The refinancing wall bites at the bottom first, before the headline spread moves."),
    "hy_oas": ("credit", "The extra yield over Treasuries paid by junk-rated companies as a group.",
               "It is the headline price of corporate credit risk."),
    "ig_oas": ("credit", "The extra yield over Treasuries paid by investment-grade companies.",
               "A rise here means credit stress has reached the strongest borrowers."),
    "lev_loans": ("credit", "The fall in leveraged-loan prices from their one-year high.",
                  "Leveraged loans fund the most indebted private companies."),
    "sloos_ci": ("credit", "The share of US banks tightening lending standards for businesses.",
                 "Tighter standards cut off credit to firms that need to roll debt."),
    "ecb_bls": ("credit", "The share of euro-area banks tightening lending standards for businesses.",
                "Tighter standards cut off credit to firms that need to roll debt."),
    "kre_rel_spy": ("credit", "Regional bank shares against the S&P 500 over three months.",
                    "Sharp underperformance has preceded bank funding problems."),
    "kbe_rel_spy": ("credit", "Bank shares against the S&P 500 over three months.",
                    "Sharp underperformance has preceded bank funding problems."),
    "fr_de_10y": ("abroad", "How much more France pays than Germany to borrow for ten years.",
                  "It is the market's measure of French fiscal risk. A wide gap is the kind of pressure that eventually draws in the ECB."),
    "it_de_10y": ("abroad", "How much more Italy pays than Germany to borrow for ten years.",
                  "It is the classic gauge of euro-area sovereign stress."),
    "estr_dfr": ("abroad", "The euro overnight rate minus the ECB deposit rate.",
                 "A rise means spare cash in the euro banking system is thinning."),
    "corra_target": ("abroad", "Canada's overnight repo rate minus the Bank of Canada's policy rate.",
                     "Repo trading above target means cash is tight in Canadian funding markets."),
    "tona": ("abroad", "Japan's overnight interbank rate.",
             "It rises as the Bank of Japan tightens, which pulls Japanese money home from foreign bonds, Treasuries included."),
    "usdjpy": ("abroad", "The three-month move in the yen against the dollar.",
               "Sharp yen moves unwind carry trades that fund positions worldwide."),
    "broad_dollar": ("abroad", "The three-month move in the dollar against a broad basket of currencies.",
                     "A fast-rising dollar tightens financial conditions for everyone who borrows in dollars."),
    "em_fx": ("abroad", "The three-month move in emerging-market currencies.",
              "Falling EM currencies signal a shortage of dollars outside the US."),
    "em_oas": ("abroad", "The extra yield over Treasuries paid by emerging-market companies.",
               "It widens when dollar funding gets scarce abroad."),
    "vix": ("markets", "Expected volatility of the S&P 500 over the next month.",
            "It measures fear in equities. It is a coincident signal: by the time it is high, the move is under way."),
    "vix_term": ("markets", "Near-term expected equity volatility divided by three-month expected volatility.",
                 "Above 1 means investors are paying more for protection now than later, a sign of acute rather than slow-burning worry."),
    "stock_bond_corr": ("markets", "How closely stocks and long Treasuries have moved together over three months.",
                        "When both fall together, bonds stop cushioning portfolios and forced selling spreads."),
    "btc_rel_spx": ("markets", "Bitcoin's three-month return minus the S&P 500's.",
                    "The most liquidity-sensitive asset tends to be sold first when cash gets scarce."),
    "margin_debt_yoy": ("markets", "Annual growth in money borrowed to buy stocks.",
                        "Fast growth means more forced selling when prices fall."),
}
QUESTION_LABEL = {"supply": "Supply", "demand": "Demand", "cushion": "Cushion", "credit": "Private credit",
                  "abroad": "Abroad", "markets": "Markets"}


# ── small helpers ───────────────────────────────────────────────────────────

def _load(name: str) -> dict:
    try:
        return json.loads((DATA_DIR / name).read_text())
    except Exception as exc:  # noqa: BLE001
        logger.warning("absorption: %s unavailable (%s)", name, exc)
        return {}


def _num(v):
    try:
        f = float(v)
        return f if f == f and abs(f) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _r(v, d=2):
    return None if v is None else round(float(v), d)


def _usd(bn, signed=False) -> str:
    """Format $bn as $x.xx tn / $x bn."""
    if bn is None:
        return "n/a"
    sign = "-" if bn < 0 else ("+" if signed else "")
    a = abs(bn)
    if a >= 1000:
        return f"{sign}${a / 1000:.2f} tn"
    return f"{sign}${a:.1f} bn" if a < 10 else f"{sign}${a:.0f} bn"


def _pct(v, d=1, signed=False) -> str:
    return "n/a" if v is None else f"{v:+.{d}f}%" if signed else f"{v:.{d}f}%"


def _metric(label, text, tone="neutral", note="", as_of=None, src=None, key=False) -> dict:
    return {"label": label, "text": text, "tone": tone, "note": note, "as_of": as_of,
            "source": src, "key": key}


def _asof(s: pd.Series, t) -> float | None:
    w = s[s.index <= pd.Timestamp(t)]
    return float(w.iloc[-1]) if len(w) else None


def _weekly_hist(s: pd.Series, start="2018-06-01", d=1) -> list:
    h = s[s.index >= start]
    if len(h) > 600:
        h = h.resample("W-FRI").last().dropna()
    return [[t.strftime("%Y-%m-%d"), round(float(v), d)] for t, v in h.items()]


# ── supply ──────────────────────────────────────────────────────────────────

def _mspd_classes() -> pd.DataFrame:
    """Marketable debt outstanding by class, $bn, monthly."""
    start = (date.today() - timedelta(days=365 * 6)).isoformat()
    rows = http_get(f"{FISCAL}/v1/debt/mspd/mspd_table_1", timeout=60, params={
        "filter": f"record_date:gte:{start},security_type_desc:eq:Marketable",
        "fields": "record_date,security_class_desc,total_mil_amt",
        "page[size]": 2000, "sort": "record_date"}).json()["data"]
    df = pd.DataFrame(rows)
    df["v"] = pd.to_numeric(df["total_mil_amt"], errors="coerce") / 1000
    df = df.pivot_table(index="record_date", columns="security_class_desc", values="v", aggfunc="sum")
    df.index = pd.to_datetime(df.index)
    out = pd.DataFrame({"bills": df["Bills"], "coupons": df[[c for c in COUPON_CLASSES if c in df]].sum(axis=1)})
    out["total"] = out["bills"] + out["coupons"]
    return out.dropna().sort_index()


def _maturity_wall(record_date: str) -> dict:
    rows = http_get(f"{FISCAL}/v1/debt/mspd/mspd_table_3_market", timeout=90, params={
        "filter": f"record_date:eq:{record_date}",
        "fields": "security_class1_desc,maturity_date,issued_amt,inflation_adj_amt,redeemed_amt,interest_rate_pct",
        "page[size]": 10000}).json()["data"]
    ref = pd.Timestamp(record_date)
    horizon = ref + pd.DateOffset(years=1)
    last_year = ref.year + 10
    years, within = {}, {"bills": 0.0, "coupons": 0.0}
    within3 = total = 0.0
    secs = []  # (class, years to maturity, $tn, coupon %) for the interest projection
    for x in rows:
        mat = x.get("maturity_date")
        if not mat or mat == "null":
            continue  # subtotal rows
        amt = sum(_num(x.get(k)) or 0 for k in ("issued_amt", "inflation_adj_amt", "redeemed_amt")) / 1000
        kind = "bills" if x["security_class1_desc"].startswith("Bills") else "coupons"
        t = pd.Timestamp(mat)
        if t <= ref:
            continue
        total += amt
        secs.append((x["security_class1_desc"], (t - ref).days / 365.25, amt / 1000,
                     _num(x.get("interest_rate_pct"))))
        key = str(t.year) if t.year <= last_year else f"{last_year + 1}+"
        years.setdefault(key, {"bills": 0.0, "coupons": 0.0})[kind] += amt
        if t <= horizon:
            within[kind] += amt
        if t <= ref + pd.DateOffset(years=3):
            within3 += amt
    keys = sorted(years, key=lambda k: int(k.rstrip("+")) + (0.5 if k.endswith("+") else 0))
    return {"_secs": secs, "as_of": record_date, "total": _r(total, 0),
            "within_12m": {k: _r(v, 0) for k, v in within.items()},
            "within_12m_pct": _r(100 * sum(within.values()) / total, 1) if total else None,
            "within_3y_pct": _r(100 * within3 / total, 1) if total else None,
            "years": [{"year": k, "bills": _r(years[k]["bills"], 0), "coupons": _r(years[k]["coupons"], 0)}
                      for k in keys]}


PROJ_YEARS = 6
PROJ_SHIFTS = ((0, "Yields stay here"), (100, "Yields 1 point higher"),
               (-100, "Yields 1 point lower"), (-200, "Yields 2 points lower"))


def _interest_projection(secs: list, net_int: float, receipts: float, primary: float,
                         growth: float, bill_share: float, as_of: str) -> dict:
    """Roll the debt forward: maturing notes and bonds reprice from their own coupon to
    today's yields, bills reprice at once, and each year's deficit is borrowed at today's
    yields. Amounts in $tn. Rough by design; see the note in the payload."""
    bill_r = float(fred_series("DGS3MO", "2026-01-01").iloc[-1])
    cpn_r = statistics.fmean(float(fred_series(sid, "2026-01-01").iloc[-1]) for sid in ("DGS2", "DGS5", "DGS10"))
    buckets, floating, tips_amt, tips_int = {}, 0.0, 0.0, 0.0
    for cls, yrs, amt, rate in secs:
        if cls.startswith("Bills") or cls.startswith("Floating"):
            floating += amt
        elif cls.startswith("Inflation"):
            tips_amt += amt
            tips_int += amt * (rate or 0) / 100
        elif rate is not None:
            a, r = buckets.get(int(yrs), (0.0, 0.0))
            buckets[int(yrs)] = (a + amt, (a * r + amt * rate) / (a + amt))
    infl = 0.03  # inflation accrual on TIPS principal

    def gross(stock, fl, br):
        return sum(a * r for a, r in stock.values()) / 100 + fl * br / 100 + tips_int + tips_amt * infl

    k = net_int / gross(buckets, floating, bill_r)  # calibrate model interest to actual net interest

    def run(shift_bp):
        stock, fl, rec, prim, interest, path = dict(buckets), floating, receipts, primary, net_int, []
        br, cr = max(bill_r + shift_bp / 100, 0.1), max(cpn_r + shift_bp / 100, 0.1)
        for y in range(1, PROJ_YEARS + 1):
            mat = stock.get(0, (0.0, 0.0))[0]
            stock = {i - 1: v for i, v in stock.items() if i >= 1}
            borrow = prim + interest
            add = mat + (1 - bill_share) * borrow
            fl += bill_share * borrow
            a5, r5 = stock.get(5, (0.0, 0.0))
            stock[5] = (a5 + add, (a5 * r5 + add * cr) / (a5 + add))
            interest = k * gross(stock, fl, br)
            rec *= 1 + growth / 100
            prim *= 1 + growth / 100
            path.append({"year": pd.Timestamp(as_of).year + y, "interest": round(interest, 2),
                         "pct": round(100 * interest / rec, 1)})
        return path

    today = 100 * net_int / receipts
    lo, hi = -500.0, 300.0  # parallel shift that leaves the share where it is today at the horizon
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid)[-1]["pct"] < today else (lo, mid)
    return {
        "as_of": as_of, "today_pct": round(today, 1), "breakeven_shift_bp": round((lo + hi) / 2 / 5) * 5,
        "horizon": pd.Timestamp(as_of).year + PROJ_YEARS,
        "scenarios": [{"shift_bp": sh, "label": lab, "path": run(sh)} for sh, lab in PROJ_SHIFTS],
        "assumptions": {"bill_rate": round(bill_r, 2), "new_coupon_rate": round(cpn_r, 2), "growth": round(growth, 1),
                        "bill_share": round(100 * bill_share, 1), "primary_deficit_tn": round(primary, 2)},
        "note": f"Maturing notes and bonds are refinanced from their own coupons to {cpn_r:.1f}% (the average of the "
                f"2, 5 and 10-year yields); bills and floating-rate notes pay {bill_r:.1f}%. The deficit before "
                f"interest and federal receipts both grow {growth:.1f}% a year, and new borrowing keeps today's "
                "split between bills and longer debt. Shifts move every yield by the same amount, at once. "
                "A rough projection of the arithmetic, not a forecast of yields or of policy.",
    }


def _mts() -> dict:
    """Trailing-12-month federal receipts, outlays and selected functions, $bn."""
    start = (date.today() - timedelta(days=365 * 6 + 60)).isoformat()
    rows = http_get(f"{FISCAL}/v1/accounting/mts/mts_table_9", timeout=90, params={
        "filter": f"record_date:gte:{start}",
        "fields": "record_date,classification_desc,current_month_rcpt_outly_amt,src_line_nbr",
        "page[size]": 10000, "sort": "record_date"}).json()["data"]
    df = pd.DataFrame(rows)
    df["v"] = pd.to_numeric(df["current_month_rcpt_outly_amt"], errors="coerce") / 1e9
    df["line"] = pd.to_numeric(df["src_line_nbr"], errors="coerce")
    df = df.dropna(subset=["v"])
    months = {}
    for d, g in df.groupby("record_date"):
        tot = g[g["classification_desc"] == "Total"].sort_values("line")
        if len(tot) < 2:
            continue
        rec = {"receipts": float(tot.iloc[0]["v"]), "outlays": float(tot.iloc[-1]["v"])}
        for name in ("Net Interest",) + ENTITLEMENTS:
            m = g[g["classification_desc"] == name]
            rec[name] = float(m.iloc[0]["v"]) if len(m) else float("nan")
        months[pd.Timestamp(d)] = rec
    m = pd.DataFrame(months).T.sort_index()
    t12 = m.rolling(12).sum().dropna()
    t12["entitlements"] = t12[list(ENTITLEMENTS)].sum(axis=1)
    t12["interest_pct"] = 100 * t12["Net Interest"] / t12["receipts"]
    t12["tie_pct"] = 100 * (t12["Net Interest"] + t12["entitlements"]) / t12["receipts"]
    t12["deficit"] = t12["outlays"] - t12["receipts"]
    return {"t12": t12, "as_of": t12.index[-1].strftime("%Y-%m-%d")}


def _imf_growth() -> tuple[dict, dict]:
    """Next-year nominal growth proxy per country: IMF real GDP growth + CPI inflation."""
    yr = date.today().year + 1
    out = {}
    try:
        vals = {}
        for ind in ("NGDP_RPCH", "PCPIPCH"):
            r = http_get(f"{IMF_BASE}/{ind}/{'/'.join(IMF_CODES.values())}", headers=IMF_HEADERS,
                         params={"periods": f"{yr - 1},{yr}"})
            vals[ind] = r.json()["values"][ind]
        for cc, code in IMF_CODES.items():
            real = _num((vals["NGDP_RPCH"].get(code) or {}).get(str(yr)))
            cpi = _num((vals["PCPIPCH"].get(code) or {}).get(str(yr)))
            if real is not None and cpi is not None:
                out[cc] = {"real": real, "cpi": cpi, "nominal": round(real + cpi, 2), "year": yr}
        if not out:
            raise ValueError("no IMF growth values")
        save_seed("absorption_imf.json", {"fetched_at": now_iso(), "growth": out})
        return out, source("IMF DataMapper NGDP_RPCH + PCPIPCH", "ok", str(yr), f"{yr} projections")
    except Exception as exc:  # noqa: BLE001
        seed = load_seed("absorption_imf.json", {}) or {}
        if seed.get("growth"):
            return seed["growth"], source("IMF DataMapper growth (seed fallback)", "ok",
                                          seed.get("fetched_at", "")[:10], f"live fetch failed: {type(exc).__name__}")
        return {}, source("IMF DataMapper NGDP_RPCH + PCPIPCH", "error", None, str(exc)[:200])


def build_supply(ctx: dict, sources: list) -> dict:
    metrics, detail, points, reasons = [], {}, 0, []
    headline = {"label": "Net new notes and bonds, last 12 months", "value": "n/a", "sub": ""}
    gdp = ctx.get("gdp")
    us = (ctx["fiscal"].get("countries") or {}).get("US") or {}
    g_us = (ctx["growth"].get("US") or {}).get("nominal")

    try:
        cls = _mspd_classes()
        t = cls.index[-1]
        prev = cls[cls.index <= t - pd.DateOffset(months=12) + pd.Timedelta(days=5)].iloc[-1]
        net_c, net_b = cls["coupons"].iloc[-1] - prev["coupons"], cls["bills"].iloc[-1] - prev["bills"]
        bill_share = 100 * cls["bills"] / cls["total"]
        ctx["bill_share"] = bill_share
        headline["value"] = _usd(net_c)
        headline["as_of"] = t.strftime("%Y-%m-%d")
        metrics.append(_metric("Net new bills, last 12 months", _usd(net_b, signed=True),
                               note="Short-term debt, bought mostly by money-market funds.",
                               as_of=headline["as_of"], src="US Treasury Monthly Statement of the Public Debt"))
        net12 = (cls[["coupons", "bills"]] - cls[["coupons", "bills"]].shift(12)).dropna()
        detail["net_issuance"] = {"dates": [d.strftime("%Y-%m") for d in net12.index],
                                  "coupons": [_r(v, 0) for v in net12["coupons"]],
                                  "bills": [_r(v, 0) for v in net12["bills"]]}
        detail["net_coupon_12m"], detail["net_bill_12m"] = _r(net_c, 0), _r(net_b, 0)
        if gdp:
            headline["sub"] = f"{100 * net_c / gdp:.1f}% of GDP in longer-dated debt that needs a buyer willing to hold it"
        bs_now, bs_ago = float(bill_share.iloc[-1]), float(bill_share.iloc[-13]) if len(bill_share) > 12 else None
        if bs_now > BILL_SHARE_MAX:
            points += 1
            reasons.append(f"bills are {bs_now:.0f}% of the debt, so more of it reprices every few months")
        metrics.append(_metric(
            "Bills as a share of marketable debt", _pct(bs_now), "bad" if bs_now > BILL_SHARE_MAX else "good",
            note=f"The Treasury's borrowing advisory committee has recommended 15-{BILL_SHARE_MAX}%. Leaning on bills "
                 "keeps long-bond supply down but makes the interest bill follow short rates"
                 + (f"; a year earlier the share was {bs_ago:.1f}%." if bs_ago is not None else "."),
            as_of=headline["as_of"], src="US Treasury Monthly Statement of the Public Debt"))
        sources.append(source("US Treasury MSPD table 1 (debt by class)", "ok", headline["as_of"]))
        try:
            wall = _maturity_wall(headline["as_of"])
            detail["wall"] = wall
            w12 = wall["within_12m"]
            metrics.append(_metric(
                "Existing debt maturing in the next 12 months",
                f"{_usd(w12['bills'] + w12['coupons'])} ({wall['within_12m_pct']:.0f}% of the total)", "warn",
                note=f"{_usd(w12['bills'])} of bills, which roll continuously, and {_usd(w12['coupons'])} of notes and bonds. "
                     f"{wall['within_3y_pct']:.0f}% matures within three years.",
                as_of=wall["as_of"], src="US Treasury MSPD table 3 (per-security maturities)", key=True))
            detail["gross_coupon_12m"] = _r(w12["coupons"] + max(net_c, 0), 0)
            metrics.append(_metric(
                "Notes and bonds to place over the next 12 months (rough)", _usd(detail["gross_coupon_12m"]),
                note="Maturing notes and bonds plus net new supply at the last 12 months' pace. Bills come on top.",
                as_of=wall["as_of"]))
            sources.append(source("US Treasury MSPD table 3 (maturity wall)", "ok", wall["as_of"]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("maturity wall failed: %s", exc)
            sources.append(source("US Treasury MSPD table 3 (maturity wall)", "error", None, str(exc)[:200]))
    except Exception as exc:  # noqa: BLE001
        logger.warning("mspd failed: %s", exc)
        sources.append(source("US Treasury MSPD table 1 (debt by class)", "error", None, str(exc)[:200]))

    try:
        mts = _mts()
        t12 = mts["t12"]
        cur = t12.iloc[-1]
        ago = t12.iloc[-13] if len(t12) > 12 else None
        ip, tie = cur["interest_pct"], cur["tie_pct"]
        tone = "bad" if ip >= 18 else "warn" if ip >= 12 else "good"
        if ip >= 15:
            points += 1
            reasons.append(f"interest takes {ip:.0f}% of receipts")
        metrics.append(_metric(
            "Net interest as a share of federal receipts", _pct(ip), tone,
            note=f"{_usd(cur['Net Interest'])} of interest on {_usd(cur['receipts'])} of receipts over 12 months"
                 + (f"; a year earlier it was {ago['interest_pct']:.1f}%." if ago is not None else "."),
            as_of=mts["as_of"], src="US Treasury Monthly Treasury Statement table 9", key=True))
        metrics.append(_metric(
            "Interest plus entitlements as a share of receipts", _pct(tie, 0), "bad" if tie >= 100 else "warn",
            note="The 'true interest expense' measure: net interest plus Social Security, Medicare, health "
                 "(mostly Medicaid) and veterans' benefits. At 100% or more, every other dollar of spending is borrowed.",
            as_of=mts["as_of"], src="US Treasury Monthly Treasury Statement table 9"))
        d_gdp = 100 * cur["deficit"] / gdp if gdp else None
        tone = "bad" if (d_gdp or 0) >= 5 else "warn" if (d_gdp or 0) >= 3 else "good"
        if (d_gdp or 0) >= 5:
            points += 1
            reasons.append(f"the deficit is {d_gdp:.1f}% of GDP")
        metrics.append(_metric("Federal deficit, last 12 months",
                               f"{_usd(cur['deficit'])}" + (f" ({d_gdp:.1f}% of GDP)" if d_gdp else ""), tone,
                               as_of=mts["as_of"], src="US Treasury Monthly Treasury Statement table 9", key=True))
        try:
            secs = (detail.get("wall") or {}).get("_secs")
            if not secs:
                raise ValueError("no per-security maturity data")
            proj = _interest_projection(
                secs, cur["Net Interest"] / 1000, cur["receipts"] / 1000,
                (cur["deficit"] - cur["Net Interest"]) / 1000, g_us if g_us is not None else 4.5,
                float(ctx["bill_share"].iloc[-1]) / 100 if ctx.get("bill_share") is not None else 0.22, mts["as_of"])
            detail["projection"] = proj
            base = proj["scenarios"][0]["path"]
            y4 = base[min(3, len(base) - 1)]
            metrics.append(_metric(
                f"Interest share of receipts by {y4['year']} if yields stay here", _pct(y4["pct"], 0), "bad" if y4["pct"] > ip + 2 else "warn",
                note=f"Up from {ip:.1f}% today, purely from old low-coupon debt being refinanced at today's yields; "
                     f"{base[-1]['pct']:.0f}% by {base[-1]['year']}.", as_of=mts["as_of"],
                src="Projection from US Treasury MSPD table 3, MTS table 9, FRED yields", key=True))
            be = proj["breakeven_shift_bp"]
            metrics.append(_metric(
                "Change in yields needed to hold the interest share steady", f"{be / 100:+.2f} pts",
                "bad" if be <= -100 else "warn" if be < 0 else "good",
                note=f"The move in all yields, starting now, that would leave interest at {ip:.1f}% of receipts in "
                     f"{proj['horizon']}. A rough gauge of how much lower rates the arithmetic eventually calls for.",
                as_of=mts["as_of"], src="Projection from US Treasury MSPD table 3, MTS table 9, FRED yields"))
            sources.append(source("Interest-bill projection (MSPD + MTS + FRED yields)", "ok", mts["as_of"]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("interest projection failed: %s", exc)
            sources.append(source("Interest-bill projection", "error", None, str(exc)[:200]))
        h = t12[t12.index >= "2021-01-01"]
        detail["interest_history"] = {"dates": [d.strftime("%Y-%m") for d in h.index],
                                      "interest_pct": [_r(v, 1) for v in h["interest_pct"]],
                                      "tie_pct": [_r(v, 1) for v in h["tie_pct"]]}
        sources.append(source("US Treasury MTS table 9 (receipts and outlays)", "ok", mts["as_of"]))
    except Exception as exc:  # noqa: BLE001
        logger.warning("mts failed: %s", exc)
        sources.append(source("US Treasury MTS table 9 (receipts and outlays)", "error", None, str(exc)[:200]))

    avg = (us.get("avg_interest_rate") or {}).get("value")
    y10 = (us.get("yield_10y") or {}).get("value")
    if avg is not None and y10 is not None:
        metrics.append(_metric(
            "Rollover gap: 10-year yield against the average rate on the debt",
            f"{y10:.2f}% vs {avg:.2f}%", "bad" if y10 - avg >= 1 else "warn" if y10 > avg else "good",
            note="Maturing debt reprices from the average rate towards today's yields, so the interest bill "
                 "keeps rising even if yields stop going up.",
            as_of=(us.get("avg_interest_rate") or {}).get("as_of"), src="US Treasury FiscalData; FRED DGS10"))
    g = (ctx["growth"].get("US") or {}).get("nominal")
    if y10 is not None and g is not None:
        rg = y10 - g
        if rg > RG_MARGIN:
            points += 1
            reasons.append("the 10-year yield is above nominal growth")
        metrics.append(_metric(
            "10-year yield minus nominal growth", f"{rg:+.2f} pts",
            "bad" if rg > RG_MARGIN else "warn" if rg > -RG_MARGIN else "good",
            note=f"Yield {y10:.2f}% against IMF-projected nominal growth of {g:.1f}% for {ctx['growth']['US']['year']}. "
                 "Positive with a deficit means debt grows faster than the economy without any new spending.",
            key=True))

    (detail.get("wall") or {}).pop("_secs", None)
    level = "strain" if points >= 3 else "watch" if points == 2 else "ok"
    label = {"ok": "Manageable", "watch": "Heavy", "strain": "Very heavy"}[level]
    text = (("The load is large on every measure: " if points == 4 else "Pressure points: ") + "; ".join(reasons) + "."
            if reasons else "None of the load measures is beyond its threshold.")
    return {"id": "supply", "title": "Supply", "question": "How much must be absorbed?",
            "verdict": {"level": level, "label": label, "text": text,
                        "rule": f"One point each: 10y yield more than {RG_MARGIN} pts above nominal growth; deficit at or "
                                f"above 5% of GDP; net interest at or above 15% of receipts; bills above {BILL_SHARE_MAX}% "
                                "of marketable debt. 0-1 manageable, 2 heavy, 3-4 very heavy."},
            "headline": headline, "metrics": metrics, "detail": detail}


# ── demand ──────────────────────────────────────────────────────────────────

def _auction_scores(auctions: dict) -> dict:
    """Per-country quality of recent nominal coupon auctions, from auctions.json history."""
    skip = ("bill", "TIPS", "FRN", "€i", "RRB", "ILB", "linker")
    per = {}
    for key, rows in (auctions.get("history") or {}).items():
        cc, tenor = key.split("|", 1)
        if any(s.lower() in tenor.lower() for s in skip):
            continue
        rows = sorted((r for r in rows if r and r[0]), key=lambda r: r[0])
        for i, r in enumerate(rows):
            cutoff = (pd.Timestamp(r[0]) - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
            hist = [h for h in rows[:i] if h[0] >= cutoff]
            parts = []
            for col, sign in ((1, 1), (2, -1)):
                vals = [h[col] for h in hist if h[col] is not None]
                if r[col] is None or len(vals) < 6:
                    continue
                sd = statistics.pstdev(vals)
                parts.append(sign * ((r[col] - statistics.fmean(vals)) / sd if sd > 1e-9 else 0.0))
            if not parts:
                continue
            score = sum(parts) / len(parts)
            per.setdefault(cc, []).append({
                "date": r[0], "tenor": tenor, "btc": r[1], "tail_bp": r[2], "yield": r[3], "score": round(score, 2),
                "rating": "strong" if score >= 0.6 else "weak" if score <= -0.6 else "neutral"})
    out = {}
    for cc, lst in per.items():
        lst.sort(key=lambda r: r["date"])
        last = lst[-AUCTION_N:]
        if len(last) < 5:
            continue
        avg = statistics.fmean(r["score"] for r in last)
        weak = sum(r["rating"] == "weak" for r in last)
        strong = sum(r["rating"] == "strong" for r in last)
        label = ("weak" if avg <= -0.5 or weak >= 6 else "soft" if avg <= -0.2 or weak >= 4
                 else "strong" if avg >= 0.4 else "normal")
        roll = pd.Series([r["score"] for r in lst], index=[r["date"] for r in lst]).rolling(AUCTION_N).mean().dropna()
        out[cc] = {"n": len(last), "weak": weak, "strong": strong, "neutral": len(last) - weak - strong,
                   "avg_score": round(avg, 2), "label": label, "as_of": last[-1]["date"],
                   "last": last[::-1], "rolling": [[d, round(float(v), 2)] for d, v in roll.items()]}
    return out


def build_demand(ctx: dict, sources: list) -> dict:
    metrics, detail = [], {}
    ind, lead = ctx["ind"], ctx["lead"]
    level_pts = {"strain": [], "watch": []}
    headline = {"label": f"Last {AUCTION_N} US note and bond auctions", "value": "n/a", "sub": ""}

    scores = _auction_scores(ctx["auctions"])
    detail["auctions_by_country"] = {cc: {k: v for k, v in s.items() if k != "last"} for cc, s in scores.items()}
    us = scores.get("US")
    if us:
        headline.update(value=f"{us['weak']} weak, {us['strong']} strong", as_of=us["as_of"],
                        sub=f"Overall: {us['label']}. Each auction is scored against two years of the same maturity.")
        detail["us_auctions"] = us["last"]
        if us["label"] == "weak":
            level_pts["strain"].append("recent auctions have been weak")
        elif us["label"] == "soft":
            level_pts["watch"].append("recent auctions have been soft")
        sources.append(source("auctions.json (US coupon auction scores)", "ok", us["as_of"]))
    else:
        sources.append(source("auctions.json (US coupon auction scores)", "error", None, "no scored US auctions"))

    def ind_metric(iid, label, fmt, note, key=False, bucket="watch", reason=None):
        x = ind.get(iid)
        if not x or x.get("status") != "ok":
            return
        st = x.get("stats") or {}
        flagged = bool(st.get("stress_zone"))
        if flagged and reason:
            level_pts[bucket].append(reason)
        p = st.get("dir_pct")
        metrics.append(_metric(label, fmt(x["latest"]) + (f" ({p:.0f}th percentile)" if p is not None else ""),
                               "bad" if flagged else "neutral", note=note, as_of=x.get("as_of"),
                               src=x.get("source"), key=key))

    tk = lead.get("dealer_takedown")
    if tk and tk.get("status") == "ok":
        st = tk.get("stats") or {}
        if tk.get("state") == "elevated":
            level_pts["strain"].append("dealers are being left with a rising share of auctions")
        elif tk.get("state") == "building":
            level_pts["watch"].append("the dealer share of auctions is creeping up")
        metrics.append(_metric(
            "Share of auctions left with dealers (3 months)", f"{tk['latest']:.1f}% ({tk.get('state')})",
            {"elevated": "bad", "building": "warn"}.get(tk.get("state"), "good"),
            note="Dealers must bid at every auction, so they take what end investors do not want. "
                 "A low share means real buyers are showing up.", as_of=tk.get("as_of"), src=tk.get("source"), key=True))
    ind_metric("term_premium_10y", "Extra yield demanded for long bonds (term premium)", lambda v: f"{v:.2f}%",
               PLAIN["term_premium_10y"][2], key=True, reason="buyers are demanding a high premium for long bonds")
    ind_metric("pd_ust_net", "Treasuries on dealers' books", lambda v: _usd(v), PLAIN["pd_ust_net"][2], key=True,
               reason="dealers' books are unusually full")
    ind_metric("move", "Bond-market volatility (MOVE)", lambda v: f"{v:.0f}", PLAIN["move"][2])

    hold = ((ctx["holdings"].get("countries") or {}).get("US") or {}).get("holders") or {}
    lv, dates = hold.get("levels") or {}, hold.get("dates") or []
    if len(dates) >= 5 and lv.get("total"):
        tot = lv["total"][-1] - lv["total"][-5]
        rows = []
        for k, lab in SECTOR_LABEL.items():
            if k in lv and lv[k][-1] is not None and lv[k][-5] is not None:
                chg = lv[k][-1] - lv[k][-5]
                rows.append({"key": k, "label": lab, "chg": _r(chg, 0),
                             "share_of_change": _r(100 * chg / tot, 1) if tot else None,
                             "share_now": _r(100 * lv[k][-1] / lv["total"][-1], 1)})
        rows.sort(key=lambda r: -(r["chg"] or 0))
        detail["buyers"] = {"as_of": dates[-1], "from": dates[-5], "total_chg": _r(tot, 0), "rows": rows,
                            "source": hold.get("source"),
                            "note": "Change in holdings over four quarters. Hedge funds sit inside 'Households and "
                                    "hedge funds' in the Fed's accounts. Market values, so price moves affect the figures."}
        if rows:
            top = rows[0]
            fed = next((r for r in rows if r["key"] == "central_bank"), None)
            fgn = next((r for r in rows if r["key"] == "foreign"), None)
            bits = [f"{r['label']} {_usd(r['chg'], signed=True)}" for r in (fed, fgn) if r]
            metrics.append(_metric(
                "Biggest buyer over the last four quarters",
                f"{top['label']}: {_usd(top['chg'], signed=True)} of {_usd(tot, signed=True)}",
                note="; ".join(bits) + f". Data to {dates[-1]}.", as_of=dates[-1], src=hold.get("source"), key=True))
        sources.append(source("holdings.json (US holders by sector)", "ok", dates[-1]))

    level = "strain" if level_pts["strain"] else "watch" if level_pts["watch"] else "ok"
    label = {"ok": "Absorbing comfortably", "watch": "Absorbing, at a price", "strain": "Struggling"}[level]
    why = level_pts["strain"] + level_pts["watch"]
    text = ("Supply is clearing, but " + "; ".join(why) + "." if level == "watch"
            else "Signs of strain: " + "; ".join(why) + "." if level == "strain"
            else "Auctions are clearing normally and dealers are not being left with the supply.")
    return {"id": "demand", "title": "Demand", "question": "Who is absorbing it, and how willingly?",
            "verdict": {"level": level, "label": label, "text": text,
                        "rule": "Struggling if recent auctions score weak or the dealer share is elevated. "
                                "At a price if auctions are soft, the dealer share is building, or the term premium "
                                "or dealer inventories are flagged. Otherwise comfortable."},
            "headline": headline, "metrics": metrics, "detail": detail}


# ── cushion and quiet print tracker ─────────────────────────────────────────

def build_cushion(ctx: dict, sources: list) -> tuple[dict, dict]:
    metrics, detail = [], {}
    ind, lead, gdp_s = ctx["ind"], ctx["lead"], ctx.get("gdp_series")
    strain, watch = [], []
    headline = {"label": "Bank reserves", "value": "n/a", "sub": ""}
    tracker = {"rows": [], "headline": None, "level": None}
    fr = {}
    for sid in ("WRESBAL", "WALCL", "TREAST", "WSHOBL", "WTREGEN"):
        try:
            fr[sid] = fred_series(sid, "2017-01-01") / 1000  # $mn -> $bn
        except Exception as exc:  # noqa: BLE001
            logger.warning("fred %s failed: %s", sid, exc)
            sources.append(source(f"FRED {sid}", "error", None, str(exc)[:160]))
    try:
        fr["RRP"] = fred_series("RRPONTSYD", "2017-01-01")
    except Exception as exc:  # noqa: BLE001
        logger.warning("fred RRPONTSYD failed: %s", exc)

    res = fr.get("WRESBAL")
    rrp_now = float(fr["RRP"].iloc[-1]) if "RRP" in fr else None
    if res is not None and gdp_s is not None and len(gdp_s):
        ratio = (100 * res / gdp_s.reindex(res.index, method="ffill")).dropna()
        now, ref = float(ratio.iloc[-1]), _asof(ratio, "2019-09-11")
        headline.update(value=f"{now:.1f}% of GDP", as_of=ratio.index[-1].strftime("%Y-%m-%d"),
                        sub=f"{_usd(float(res.iloc[-1]))}. They were {ref:.1f}% of GDP when repo seized up in September 2019."
                        if ref else _usd(float(res.iloc[-1])))
        detail["reserves_gdp"] = {"history": _weekly_hist(ratio, d=2), "sep_2019": _r(ref, 2), "latest": _r(now, 2)}
        if ref and now <= ref + 0.5:
            strain.append("reserves are back near their September 2019 share of GDP")
        sources.append(source("FRED WRESBAL / GDP", "ok", headline["as_of"]))
    if rrp_now is not None:
        empty = rrp_now < 50
        metrics.append(_metric(
            "Spare cash in the Fed's reverse-repo pool", _usd(rrp_now) + (" (empty)" if empty else ""),
            "bad" if empty else "good", note=PLAIN["on_rrp"][2],
            as_of=fr["RRP"].index[-1].strftime("%Y-%m-%d"), src="FRED RRPONTSYD", key=True))

    sx = ind.get("sofr_iorb") or {}
    share = lead.get("sofr_above_iorb") or {}
    if sx.get("status") == "ok":
        v = sx["latest"]
        metrics.append(_metric("Repo rate minus the rate the Fed pays on reserves", f"{v:+.0f} bp",
                               "bad" if v > 5 else "warn" if v >= 0 else "good", note=PLAIN["sofr_iorb"][2],
                               as_of=sx.get("as_of"), src=sx.get("source"), key=True))
        if rrp_now is not None and rrp_now < 50 and v >= 0:
            watch.append("the reverse-repo buffer is empty and repo trades at or above the Fed's reserve rate")
    if share.get("status") == "ok":
        v = share["latest"]
        refv = next((r["value"] for r in share.get("refs") or [] if "2019" in r.get("label", "")), None)
        metrics.append(_metric("Ordinary days with repo above the Fed's reserve rate", f"{v:.0f}% of the last 60",
                               "bad" if v >= 60 else "warn" if v >= 20 else "good",
                               note="Excludes month-ends, when repo always jumps." +
                                    (f" It was {refv:.0f}% just before September 2019." if refv is not None else ""),
                               as_of=share.get("as_of"), src=share.get("source"), key=True))
        if v >= 60:
            strain.append("repo is persistently above the Fed's reserve rate")
        elif v >= 20:
            watch.append("repo is above the Fed's reserve rate on a growing share of days")
    for iid, label, fmt, key in (("hf_repo_borrowing", "Hedge fund repo borrowing", _usd, True),
                                 ("srf_usage", "Fed standing repo facility usage", _usd, False),
                                 ("discount_window", "Discount window borrowing", _usd, False),
                                 ("sponsored_repo", "Sponsored repo volume", _usd, False)):
        x = ind.get(iid)
        if not x or x.get("status") != "ok":
            continue
        st = x.get("stats") or {}
        flagged = bool(st.get("stress_zone"))
        if flagged and iid == "hf_repo_borrowing":
            watch.append("leveraged Treasury holders are borrowing a record amount in repo")
        p = st.get("dir_pct")
        metrics.append(_metric(label, fmt(x["latest"]) + (f" ({p:.0f}th percentile)" if p is not None else ""),
                               "bad" if flagged else "neutral", note=PLAIN[iid][2], as_of=x.get("as_of"),
                               src=x.get("source"), key=key))

    # quiet print tracker
    def row(label, s, what, good_up=None, d=0, units="$bn"):
        if s is None or len(s) < 60:
            return None
        t = s.index[-1]
        now = float(s.iloc[-1])
        chg = lambda days: _r(now - a, d) if (a := _asof(s, t - pd.Timedelta(days=days))) is not None else None  # noqa: E731
        ytd_base = _asof(s, pd.Timestamp(year=t.year, month=1, day=1) - pd.Timedelta(days=1))
        r = {"label": label, "latest": _r(now, d), "units": units, "chg_13w": chg(91), "chg_52w": chg(364),
             "chg_ytd": _r(now - ytd_base, d) if ytd_base is not None else None, "what": what,
             "as_of": t.strftime("%Y-%m-%d"), "history": _weekly_hist(s, d=max(d, 1))}
        tracker["rows"].append(r)
        return r

    w = row("Fed balance sheet", fr.get("WALCL"), "Total Fed assets. Growth creates reserves; this is the print.")
    row("Fed Treasury holdings", fr.get("TREAST"), "Treasuries the Fed owns outright.")
    b = row("of which Treasury bills", fr.get("WSHOBL"),
            "Bill purchases are how the Fed adds reserves without calling it QE (reserve-management purchases).")
    row("Bank reserves", res, "What the banking system actually ends up with after the Treasury's cash balance and other drains.")
    row("Treasury cash balance (TGA)", fr.get("WTREGEN"), "When this rises, cash leaves the banking system; when it falls, cash returns.")
    bs = ctx.get("bill_share")
    if bs is not None:
        row("Bills as a share of marketable debt", bs,
            "Issuing more bills and fewer long bonds takes duration off the market, a quiet substitute for Fed buying.",
            d=1, units="%")
    if w:
        c52, c13 = w["chg_52w"], w["chg_13w"]
        ann13 = None if c13 is None else c13 * 4
        tracker["level"] = ("adding" if (ann13 or 0) > 100 else "draining" if (ann13 or 0) < -100 else "flat")
        tracker["headline"] = (f"Fed balance sheet {_usd(c52, signed=True)} over 12 months"
                               + (f", {_usd(c13, signed=True)} over the last 3 months" if c13 is not None else ""))
        tracker["sub"] = (f"Treasury bills account for {_usd(b['chg_52w'], signed=True)} of the 12-month change. "
                          if b and b["chg_52w"] is not None else "") + \
                         "This is liquidity already being added without a crisis or an announcement."
        metrics.append(_metric("Quiet print: Fed balance sheet over 12 months", _usd(c52, signed=True),
                               "neutral", note=tracker["sub"], as_of=w["as_of"], src="FRED WALCL", key=True))
        sources.append(source("FRED WALCL, TREAST, WSHOBL, WTREGEN", "ok", w["as_of"]))
    tracker["note"] = ("Changes in $bn unless stated. 'Adding' means the balance sheet grew at more than a $100bn "
                       "annual pace over the last 13 weeks.")

    level = "strain" if strain else "watch" if watch else "ok"
    label = {"ok": "Ample", "watch": "Thinning", "strain": "Thin"}[level]
    why = strain + watch
    text = ("; ".join(why)[:1].upper() + "; ".join(why)[1:] + "." if why
            else "Reserves are well above past scarcity levels and repo is trading below the Fed's reserve rate.")
    cushion = {"id": "cushion", "title": "Cushion", "question": "How much room before the Fed must act?",
               "verdict": {"level": level, "label": label, "text": text,
                           "rule": "Thin if repo is above the Fed's reserve rate on 60% or more of ordinary days, or "
                                   "reserves are within 0.5 points of their September 2019 share of GDP. Thinning if the "
                                   "reverse-repo pool is under $50bn with repo at or above the reserve rate, the share of "
                                   "days is 20% or more, or hedge fund repo borrowing is flagged. Otherwise ample."},
               "headline": headline, "metrics": metrics, "detail": detail}
    return cushion, tracker


# ── flags ───────────────────────────────────────────────────────────────────

def build_flags(ctx: dict) -> list:
    flags = []

    def add(x, kind):
        st = x.get("stats") or {}
        p, z = st.get("dir_pct"), st.get("dir_z")
        q, what, why = PLAIN.get(x["id"], ("markets", x.get("label", x["id"]), x.get("why") or x.get("note") or ""))
        extreme = (p is not None and p >= EXTREME_PCT) or (z is not None and z >= EXTREME_Z)
        if p is not None and p >= FLAG_PCT:
            trig = f"At the {p:.0f}th percentile of its history in the stress direction (flag at {FLAG_PCT}, red at {EXTREME_PCT:g})."
        else:
            trig = f"{z:.1f} standard deviations from its three-year average in the stress direction (flag at {FLAG_Z})."
        flags.append({"id": x["id"], "kind": kind, "label": x.get("label"), "question": q,
                      "question_label": QUESTION_LABEL[q], "latest": x.get("latest"), "units": x.get("units"),
                      "pct": p, "z": z, "severity": "extreme" if extreme else "flag", "what": what, "why": why,
                      "trigger": trig, "chg_3m": st.get("chg_3m"), "as_of": x.get("as_of"),
                      "stale": bool(x.get("stale")), "direction": x.get("direction")})

    for x in ctx["ind"].values():
        if x.get("status") == "ok" and (x.get("stats") or {}).get("stress_zone"):
            add(x, "indicator")
    for x in ctx["lead"].values():
        if x.get("status") == "ok" and x.get("state") == "elevated":
            add(x, "leading")
    order = list(QUESTION_LABEL)
    flags.sort(key=lambda f: (order.index(f["question"]), f["severity"] != "extreme", -(f["pct"] or 0)))
    return flags


# ── countries ───────────────────────────────────────────────────────────────

def _change_over_days(hist: list, days: int):
    """Change in bp over ~`days` calendar days, from [date, value] points of any frequency.
    (hist[-64] assumed daily data; on monthly history it reached about 5 years back.)
    Returns None when the history does not reach back that far or the nearest point is >35% off the target."""
    from datetime import date as _d, timedelta as _td
    pts = [(p[0], p[1]) for p in hist if p and p[1] is not None]
    if len(pts) < 2:
        return None
    last_d = _d.fromisoformat(str(pts[-1][0])[:10])
    target = last_d - _td(days=days)
    best = min(pts[:-1], key=lambda p: abs((_d.fromisoformat(str(p[0])[:10]) - target).days))
    gap = (last_d - _d.fromisoformat(str(best[0])[:10])).days
    if abs(gap - days) > 0.35 * days:
        return None
    return round((pts[-1][1] - best[1]) * 100)


def build_countries(ctx: dict, scores: dict) -> list:
    fiscal, hold = ctx["fiscal"], ctx["holdings"]
    comp = {c.get("country"): c for c in hold.get("comparison") or []}
    out = []
    for cc in fiscal.get("order") or list((fiscal.get("countries") or {})):
        c = (fiscal.get("countries") or {}).get(cc) or {}
        y = c.get("yield_10y") or {}
        hist = [p for p in y.get("history") or [] if p and p[1] is not None]
        chg3 = _change_over_days(hist, 91)
        debt, dfc = (c.get("debt_gdp") or {}).get("value"), (c.get("deficit_gdp") or {}).get("value")
        net_i = (c.get("interest_net_gdp") or {}).get("value")
        g = (ctx["growth"].get(cc) or {}).get("nominal")
        r = y.get("value")
        rg = None if r is None or g is None else round(r - g, 2)
        primary = None if dfc is None or net_i is None else round(dfc - net_i, 2)
        drift = (None if rg is None or debt is None or primary is None
                 else round(rg / (100 + g) * debt + primary, 1))
        h = comp.get(cc) or {}
        a = scores.get(cc) or {}
        out.append({
            "cc": cc, "name": c.get("name"), "debt_gdp": debt, "deficit_gdp": dfc, "primary_deficit_gdp": primary,
            "interest_revenue": (c.get("interest_net_revenue") or {}).get("value"),
            "yield_10y": r, "yield_as_of": y.get("as_of"), "chg_1m_bp": y.get("chg_1m_bp"), "chg_3m_bp": chg3,
            "chg_1y_bp": y.get("chg_1y_bp"), "nominal_growth": g, "r_minus_g": rg, "debt_drift": drift,
            "foreign_share": h.get("foreign"), "cb_share": h.get("central_bank"),
            "cb_chg_12m_pct": h.get("cb_qt_pct_12m"), "holders_as_of": h.get("as_of"),
            "auctions": {k: a.get(k) for k in ("label", "weak", "strong", "n", "as_of")} if a else None,
            "yield_history": [[p[0], p[1]] for p in hist[::5]] + ([hist[-1]] if hist else []),
        })
    return out


# ── assembly ────────────────────────────────────────────────────────────────

def build_absorption() -> dict:
    t0 = time.time()
    sources = []
    ctx = {"fiscal": _load("fiscal.json"), "holdings": _load("holdings.json"), "auctions": _load("auctions.json"),
           "ind": {x["id"]: x for x in _load("indicators.json").get("indicators") or []},
           "lead": {x["id"]: x for x in _load("leading.json").get("series") or []}}
    try:
        g = fred_series("GDP", "2015-01-01")
        ctx["gdp_series"], ctx["gdp"] = g, float(g.iloc[-1])
        sources.append(source("FRED GDP (nominal, annual rate)", "ok", g.index[-1].strftime("%Y-%m-%d")))
    except Exception as exc:  # noqa: BLE001
        logger.warning("GDP failed: %s", exc)
        sources.append(source("FRED GDP (nominal, annual rate)", "error", None, str(exc)[:160]))
    ctx["growth"], src = _imf_growth()
    sources.append(src)

    blocks = {}
    for name, fn in (("supply", build_supply), ("demand", build_demand)):
        try:
            blocks[name] = fn(ctx, sources)
        except Exception as exc:  # noqa: BLE001
            logger.exception("absorption %s failed", name)
            sources.append(source(f"absorption {name}", "error", None, f"{type(exc).__name__}: {exc}"[:200]))
    tracker = {"rows": []}
    try:
        blocks["cushion"], tracker = build_cushion(ctx, sources)
    except Exception as exc:  # noqa: BLE001
        logger.exception("absorption cushion failed")
        sources.append(source("absorption cushion", "error", None, f"{type(exc).__name__}: {exc}"[:200]))
    flags, countries = [], []
    try:
        flags = build_flags(ctx)
    except Exception as exc:  # noqa: BLE001
        logger.exception("absorption flags failed")
        sources.append(source("absorption flags", "error", None, f"{type(exc).__name__}: {exc}"[:200]))
    try:
        scores = (blocks.get("demand") or {}).get("detail", {}).get("auctions_by_country") or {}
        countries = build_countries(ctx, scores)
    except Exception as exc:  # noqa: BLE001
        logger.exception("absorption countries failed")
        sources.append(source("absorption countries", "error", None, f"{type(exc).__name__}: {exc}"[:200]))
    for q in blocks.values():
        q["flags"] = [f["id"] for f in flags if f["question"] == q["id"]]

    payload = {
        "generated_at": now_iso(), "sources": sources,
        "questions": [blocks[k] for k in ("supply", "demand", "cushion") if k in blocks],
        "tracker": tracker, "flags": flags, "countries": countries,
        "method": {
            "purpose": "A description of where US debt absorption stands, organised as supply, demand and cushion. "
                       "The verdicts are rule-based summaries of current readings, not forecasts or timing signals.",
            "flags": f"An indicator is flagged when it is at or beyond the {FLAG_PCT}th percentile of its history in the "
                     f"stress direction or {FLAG_Z} standard deviations from its three-year average; red at "
                     f"{EXTREME_PCT:g} or {EXTREME_Z}. Early-warning tells are flagged when their state is 'elevated'.",
            "auction_score": f"Each nominal note or bond auction is compared with the same country and maturity over the "
                             f"prior two years: the average of its bid-to-cover z-score and the negative of its tail "
                             f"z-score. Weak at -0.6 or below, strong at +0.6 or above. The label uses the last "
                             f"{AUCTION_N}: weak if the average is -0.5 or below or six are weak; soft if -0.2 or below "
                             f"or four are weak; strong if +0.4 or above.",
            "debt_drift": "Yearly change in debt-to-GDP if the whole debt paid today's 10-year yield: "
                          "(yield - nominal growth) / (1 + growth) x debt ratio, plus the primary deficit. "
                          "Growth is the IMF's next-year real growth plus CPI inflation. It overstates the near-term "
                          "drift where the average rate on the debt is still below today's yields.",
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    dump(OUT, payload)
    return payload


if __name__ == "__main__":
    import fred_client  # noqa: F401  (loads FRED_API_KEY from .env)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    p = build_absorption()
    for q in p["questions"]:
        print(f"\n{q['title']}: {q['verdict']['label']} — {q['verdict']['text']}")
        print(f"  {q['headline']['label']}: {q['headline']['value']} | {q['headline']['sub']}")
        for m in q["metrics"]:
            print(f"  {'*' if m['key'] else ' '} [{m['tone']:7s}] {m['label']}: {m['text']}")
        print("  flags:", q["flags"])
    print("\nTracker:", p["tracker"].get("headline"), "|", p["tracker"].get("level"))
    for r in p["tracker"]["rows"]:
        print(f"  {r['label']}: {r['latest']} {r['units']} 13w {r['chg_13w']} 52w {r['chg_52w']} ytd {r['chg_ytd']}")
    print("\nFlags:")
    for f in p["flags"]:
        print(f"  [{f['question']:7s}] {f['severity']:7s} {f['label']}: {f['latest']} {f['units']} pct={f['pct']}")
    print("\nCountries:")
    for c in p["countries"]:
        print(f"  {c['cc']} debt {c['debt_gdp']} 10y {c['yield_10y']} 3m {c['chg_3m_bp']}bp g {c['nominal_growth']} "
              f"r-g {c['r_minus_g']} drift {c['debt_drift']} auctions {c['auctions']}")
    for s in p["sources"]:
        if s["status"] != "ok":
            print("SOURCE", s)
