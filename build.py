#!/usr/bin/env python3
"""Build the static data for the public macro dashboard.

Stateless: every run creates a fresh SQLite workspace, backfills full history
from the free sources (FRED, yfinance, SPDR, iShares, NY Fed, Treasury
FiscalData, OFR/BIS/TIC), then exports every payload the frontend needs as
JSON under site/data/.

The one stateful exception is IBIT BTC-in-trust: iShares publishes only the
current day's holdings, so accumulated history lives in seed/ibit_btc.json,
which this script merges in and re-exports with today's point appended. The
CI workflow commits the updated seed back to the repo.
"""
import json
import logging
from datetime import date, timedelta
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger("build")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "site" / "data"
SEED_FILE = ROOT / "seed" / "ibit_btc.json"
MAX_EMPTY_FRAC = 0.2

import database as db          # noqa: E402
import macro_collector as mc   # noqa: E402
import payloads                # noqa: E402


def _dump(name: str, obj) -> None:
    path = DATA_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))
    logger.info("wrote %s (%.0f KB)", name, path.stat().st_size / 1024)


def _fetch_index_history(ticker: str, years: int = 12) -> list[dict]:
    """VIX/VVIX daily closes straight from yfinance (the private app keeps
    these in index_snapshots via its vol collector, which isn't ported)."""
    import yfinance as yf
    start = (date.today() - timedelta(days=int(years * 365.25))).isoformat()
    hist = yf.Ticker(ticker).history(start=start, auto_adjust=False)
    out = []
    for ts, row in hist.iterrows():
        v = float(row.get("Close"))
        if v == v:
            out.append({"ts": ts.strftime("%Y-%m-%d"), "value": round(v, 2)})
    return out


def main() -> None:
    db.init_db()

    logger.info("Backfilling macro catalog (50y where available)…")
    results = mc.backfill_macro_all(years=50)
    failed = [sid for sid, n in results.items()
              if n == 0 and not db.get_latest_macro_value(sid)]
    if failed:
        logger.warning("Series with no data at all: %s", failed)
    # A source outage (e.g. FRED returning HTML) empties dozens of series at
    # once. Fail the job before touching seed/ or site/data/ so the previous
    # good deploy stays live; a normal run has zero or a handful empty.
    if len(failed) > MAX_EMPTY_FRAC * len(results):
        raise SystemExit(f"Aborting: {len(failed)}/{len(results)} series empty "
                         f"(limit {MAX_EMPTY_FRAC:.0%}) — likely a source outage")

    # IBIT seed: merge accumulated history, then re-export with today's point
    if SEED_FILE.exists():
        seed = json.loads(SEED_FILE.read_text())
        db.insert_macro_observations("IBIT_BTC", [(r["ts"], r["value"]) for r in seed])
    ibit_rows = db.get_macro_series("IBIT_BTC")
    SEED_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEED_FILE.write_text(json.dumps(
        [{"ts": r["ts"], "value": r["value"]} for r in ibit_rows], indent=0))
    logger.info("IBIT seed: %d accumulated observations", len(ibit_rows))

    # VIX / VVIX from yfinance
    index_rows = {"VIX": _fetch_index_history("^VIX"),
                  "VVIX": _fetch_index_history("^VVIX")}

    # ── Macro exports ────────────────────────────────────────────────────────
    _dump("macro_overview.json", payloads.build_macro_overview(index_rows))
    _dump("macro_velocity.json", {"instruments": mc.get_velocity_board()})

    exported = set()
    for meta in db.list_macro_metadata():
        sid = meta["series_id"]
        _dump(f"series/{sid}.json", payloads.build_series(sid))
        exported.add(sid)
    for sid in payloads.COMPUTED_SERIES:
        _dump(f"series/{sid}.json", payloads.build_series(sid))
    for sym, rows in index_rows.items():
        _dump(f"series/{sym}.json",
              {"series_id": sym, "computed": False, "observations": rows, "count": len(rows)})

    # ── Forward curves ───────────────────────────────────────────────────────
    for name, fn in (("fwd_treasury.json", payloads.build_fwd_treasury),
                     ("fwd_fedfunds.json", payloads.build_fwd_fedfunds)):
        try:
            _dump(name, fn())
        except Exception as exc:
            logger.warning("%s failed: %s", name, exc)

    # ── Liquidity exports (pre-built per range bucket) ───────────────────────
    buckets = [(365, "365"), (730, "730"), (1825, "1825"), (3650, "3650"), (0, "all")]
    for days, label in buckets:
        try:
            _dump(f"liq_headline_{label}.json", payloads.build_liq_headline(days))
            for sub in ("cb", "private", "xborder"):
                _dump(f"liq_sub_{sub}_{label}.json", payloads.build_liq_subindex(sub, days))
        except Exception as exc:
            logger.warning("liquidity bucket %s failed: %s", label, exc)
    try:
        _dump("liq_quality.json", payloads.build_liq_quality(1825))
    except Exception as exc:
        logger.warning("liq_quality failed: %s", exc)

    build_stress()
    check_freshness()
    logger.info("Build complete.")


# ── Freshness watchdog ──────────────────────────────────────────────────────
# A series "stalls" when its newest observation is much older than its own
# publishing rhythm. Cadence is inferred from the median gap between recent
# points, so computed series (sofr_iorb, 2s10s, …) are covered too. Limit is
# ~3 missed releases: daily 8d, weekly ~3w, monthly ~3m, quarterly ~10m,
# which absorbs normal publication lag (H.10 FX weekly batches, Z.1 ~8m).
# Series known to be discontinued upstream are reported but don't alert.
DISCONTINUED = {"MABMM301CNM189S"}   # OECD China M3 — ends 2018-12
# Daily data that the publisher releases in weekly batches, so a normal
# reading can be ~1.5 weeks old (and no market proxy exists to tail-fill).
LIMIT_OVERRIDE = {
    "THREEFYTP10": 15,   # NY Fed ACM term premium, weekly batches
}


def _cadence_days(obs: list[dict]) -> float:
    ds = [date.fromisoformat(o["ts"][:10]) for o in obs[-25:]]
    gaps = sorted((b - a).days for a, b in zip(ds, ds[1:]) if (b - a).days > 0)
    return gaps[len(gaps) // 2] if gaps else 1


def check_freshness() -> None:
    """Re-fetch stalled series once, then write site/data/freshness.json and,
    if anything is still stale, stale_series.md for CI to raise an alert."""
    today = date.today()
    series_dir = DATA_DIR / "series"

    def scan() -> dict:
        out = {}
        for f in sorted(series_dir.glob("*.json")):
            obs = json.loads(f.read_text()).get("observations") or []
            sid = f.stem
            if not obs:
                out[sid] = {"last": None, "age_days": None, "limit_days": None, "stale": True,
                            "status": "discontinued" if sid in DISCONTINUED else "empty"}
                continue
            last = obs[-1]["ts"][:10]
            age = (today - date.fromisoformat(last)).days
            limit = LIMIT_OVERRIDE.get(sid) or max(8, round(_cadence_days(obs) * 3.2))
            stale = age > limit
            out[sid] = {"last": last, "age_days": age, "limit_days": limit, "stale": stale,
                        "status": ("discontinued" if sid in DISCONTINUED else "stale") if stale else "ok"}
        return out

    report = scan()
    # Self-heal: transient source hiccups are the common cause — retry the
    # raw catalog series that look stale, then re-export and rescan.
    catalog = {e[0]: e for e in mc.MACRO_SERIES}
    retry = [sid for sid, r in report.items() if r["status"] in ("stale", "empty") and sid in catalog]
    if retry:
        logger.warning("Stale series, retrying fetch: %s", retry)
        start = (today - timedelta(days=int(50 * 365.25))).isoformat()
        for sid in retry:
            try:
                db.insert_macro_observations(sid, mc._fetch_series(catalog[sid], start))
                _dump(f"series/{sid}.json", payloads.build_series(sid))
            except Exception as exc:
                logger.warning("retry %s failed: %s", sid, exc)
        for sid in payloads.COMPUTED_SERIES:
            _dump(f"series/{sid}.json", payloads.build_series(sid))
        report = scan()

    # Stress-tab collectors record each source as ok | error | stub. A source
    # in "error" means today's fetch failed (stubs are paid/blocked data and
    # are documented, not alerts).
    for f in sorted((DATA_DIR / "stress").glob("*.json")):
        try:
            payload = json.loads(f.read_text())
        except ValueError:
            report[f"stress/{f.stem}"] = {"last": None, "age_days": None, "limit_days": None,
                                          "stale": True, "status": "error"}
            continue
        stack = [payload]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if o.get("status") == "error" and "name" in o and "as_of" in o:
                    report[f"stress/{f.stem}: {o['name']}"] = {
                        "last": o.get("as_of"), "age_days": None, "limit_days": None,
                        "stale": True, "status": "error", "note": (o.get("note") or "")[:200]}
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)

    _dump("freshness.json", {"generated": today.isoformat(), "series": report})
    bad = {sid: r for sid, r in report.items() if r["status"] in ("stale", "empty", "error")}
    alert = ROOT / "stale_series.md"
    if bad:
        lines = ["| Series / source | Problem | Last data | Age (days) | Limit |", "|---|---|---|---|---|"]
        lines += [f"| `{sid}` | {r['status']}{(': ' + r['note']) if r.get('note') else ''} | {r['last'] or '—'} "
                  f"| {r['age_days'] if r['age_days'] is not None else '—'} "
                  f"| {r['limit_days'] or '—'} |" for sid, r in sorted(bad.items())]
        alert.write_text("\n".join(lines) + "\n")
        logger.warning("%d series stale after retry: %s", len(bad), sorted(bad))
    elif alert.exists():
        alert.unlink()


def build_stress() -> None:
    """Stress & Auctions tab → site/data/stress/*.json. Order matters: calendar
    reads auctions.json, regime reads indicators.json + calendar.json, absorption
    reads indicators, leading, auctions, holdings and fiscal."""
    from stress_common import dump

    def _indicators():
        import stress_indicators
        stress_indicators.build_indicators()

    def _leading():
        import stress_leading
        stress_leading.build_leading()

    def _auctions():
        import stress_auctions
        dump("auctions.json", stress_auctions.build_auctions())

    def _holdings():
        import stress_holdings
        dump(stress_holdings.OUT, stress_holdings.build_holdings())

    def _fiscal():
        import stress_fiscal
        dump("fiscal.json", stress_fiscal.build_fiscal())

    def _absorption():
        import stress_absorption
        stress_absorption.build_absorption()

    def _calendar():
        import stress_calendar
        dump("calendar.json", stress_calendar.build_calendar())

    def _regime():
        import stress_regime
        stress_regime.build_regime()

    def _outlook():
        import stress_outlook
        stress_outlook.build_outlook()

    for name, fn in (("indicators", _indicators), ("leading", _leading), ("auctions", _auctions),
                     ("holdings", _holdings), ("fiscal", _fiscal),
                     ("absorption", _absorption), ("calendar", _calendar), ("regime", _regime),
                     ("outlook", _outlook)):
        try:
            fn()
        except Exception as exc:
            logger.warning("stress %s failed: %s", name, exc)


if __name__ == "__main__":
    main()
