"""Shared stdlib helpers for the trading model: paths, polite cached HTTP, FRED / Yahoo
fetchers, point-in-time lookups and small statistics. No third-party packages (none on this box).

Every fetch goes through `cached()`: a file under model/data/ is reused while younger than
max_age_h; on a network error the old file is returned and the source is marked stale in
SOURCES (never crash the 4-hourly run because one site is down).
"""
from __future__ import annotations

import bisect
import csv
import datetime as dt
import io
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "seed"      # dashboard: seed/ holds the committed cache + published CSV
REPO = MODEL.parent
DATA_ROOT = REPO
DATA = MODEL / "howell_cache"                        # polite-fetch cache; committed so CI/offline runs have a fallback
OUT = REPO / ".cache"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

UA = "Mozilla/5.0 (X11; Linux x86_64) household-model/1.0 (personal research, low volume)"
SOURCES: dict[str, dict] = {}   # name -> {ok, stale, fetched, error, last_obs}
TODAY = dt.date.today()


class SourceDown(Exception):
    pass


def log(*a):
    print("[model]", *a, file=sys.stderr, flush=True)


def http_get(url: str, timeout: float = 40, headers: dict | None = None, data: bytes | None = None) -> bytes:
    h = {"User-Agent": UA, "Accept": "*/*"}
    h.update(headers or {})
    last = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers=h, data=data)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise SourceDown(f"{url[:90]}: {last}")


def cached(name: str, url: str, max_age_h: float, timeout: float = 40,
           headers: dict | None = None, validate=None) -> bytes:
    """Return bytes for url, from model/data/<name> when fresh. Marks SOURCES[name]."""
    p = DATA / name
    age_h = (time.time() - p.stat().st_mtime) / 3600 if p.exists() else 1e9
    st = SOURCES.setdefault(name, {})
    if age_h < max_age_h:
        st.update(ok=True, stale=False, fetched=_mtime(p), cache=True)
        return p.read_bytes()
    try:
        b = http_get(url, timeout=timeout, headers=headers)
        if validate is not None:
            validate(b)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(b)
        tmp.replace(p)
        st.update(ok=True, stale=False, fetched=_mtime(p), cache=False, error=None)
        return b
    except Exception as e:  # noqa: BLE001
        if p.exists():
            log(f"{name}: fetch failed, using cache from {_mtime(p)} ({e})")
            st.update(ok=True, stale=True, fetched=_mtime(p), error=str(e)[:200])
            return p.read_bytes()
        st.update(ok=False, stale=True, fetched=None, error=str(e)[:200])
        raise SourceDown(f"{name}: {e}") from e


def _mtime(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes")


# ---------------------------------------------------------------- dates
def s2d(s: str) -> dt.date:
    return dt.date.fromisoformat(s[:10])


def d2s(d: dt.date | None) -> str | None:
    return d.isoformat() if d is not None else None


def fridays(start: dt.date, end: dt.date) -> list[dt.date]:
    d = start + dt.timedelta(days=(4 - start.weekday()) % 7)
    out = []
    while d <= end:
        out.append(d)
        d += dt.timedelta(days=7)
    return out


def add_bdays(d: dt.date, n: int) -> dt.date:
    while n > 0:
        d += dt.timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


# ---------------------------------------------------------------- series
class Series:
    """Sorted (date, value) pairs with point-in-time lookup. `avail` = date the value became
    public (release date); lookups use avail, never the reference date."""

    def __init__(self, pairs, lag_days: int = 0, avail=None, name: str = ""):
        pairs = sorted((p for p in pairs if p[1] is not None and not _isnan(p[1])), key=lambda x: x[0])
        self.ref = [p[0] for p in pairs]
        self.val = [float(p[1]) for p in pairs]
        if avail is not None:
            self.avail = [avail(r) for r in self.ref]
        else:
            self.avail = [r + dt.timedelta(days=lag_days) for r in self.ref]
        # release dates must be monotone for bisect
        for i in range(1, len(self.avail)):
            if self.avail[i] < self.avail[i - 1]:
                self.avail[i] = self.avail[i - 1]
        self.name = name

    def __len__(self):
        return len(self.val)

    def asof(self, d: dt.date, max_stale_days: int | None = None):
        """Latest value public on or before d (None if none / too stale)."""
        i = bisect.bisect_right(self.avail, d) - 1
        if i < 0:
            return None
        if max_stale_days is not None and (d - self.ref[i]).days > max_stale_days:
            return None
        return self.val[i]

    def asof_ref(self, d: dt.date):
        i = bisect.bisect_right(self.avail, d) - 1
        return self.ref[i] if i >= 0 else None

    def at_ref(self, d: dt.date):
        """Value by reference date (latest ref <= d), ignoring release lag (for prices)."""
        i = bisect.bisect_right(self.ref, d) - 1
        return self.val[i] if i >= 0 else None

    def last(self):
        return (self.ref[-1], self.val[-1]) if self.val else (None, None)

    def first_date(self):
        return self.ref[0] if self.ref else None


def _isnan(x):
    try:
        return math.isnan(x)
    except TypeError:
        return False


# ---------------------------------------------------------------- FRED / Yahoo
import threading  # noqa: E402

_FRED_LOCK = threading.BoundedSemaphore(2)  # 4 concurrent triggered HTTP 403
_FRED_LAST = [0.0]
_FRED_BACKOFF_LEFT = [120.0]  # seconds of 403/429 backoff allowed per run (keeps the 4-hourly timer fast)

def fred(series_id: str, max_age_h: float = 12, lag_days: int = 1, avail=None, start: str = "1990-01-01") -> Series:
    """Keyless FRED CSV (fredgraph.csv, one series per call; ~10 s each, so cached)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"

    def _val(b):
        if not b.startswith(b"observation_date") and b"DATE" not in b[:40]:
            raise ValueError("not a FRED csv")
    name = f"fred_{series_id}.csv"
    p = DATA / name
    if p.exists() and (time.time() - p.stat().st_mtime) / 3600 < max_age_h:
        b = cached(name, url, max_age_h, timeout=60, validate=_val)
    else:
        # Keyless fredgraph.csv answers HTTP 403 to bursts (seen on a cold cache with 4 threads):
        # one FRED request at a time, >= 1.5 s apart, and back off when there is no cache to use.
        with _FRED_LOCK:
            for attempt, pause in enumerate((0, 8, 20, 40)):
                if pause:
                    if pause > _FRED_BACKOFF_LEFT[0]:
                        raise SourceDown(f"{name}: backoff budget spent")
                    _FRED_BACKOFF_LEFT[0] -= pause
                    log(f"FRED {series_id}: retry {attempt} in {pause}s")
                    time.sleep(pause)
                wait = _FRED_LAST[0] + 1.5 - time.time()
                if wait > 0:
                    time.sleep(wait)
                try:
                    b = cached(name, url, max_age_h, timeout=60, validate=_val)
                    break
                except SourceDown as e:
                    # only rate-limit answers are worth waiting for; other errors fail fast
                    if attempt == 3 or not any(c in str(e) for c in ("403", "429")):
                        raise
                finally:
                    _FRED_LAST[0] = time.time()
    pairs = []
    for row in csv.reader(io.StringIO(b.decode("utf-8", "replace"))):
        if len(row) < 2 or not row[0][:1].isdigit():
            continue
        try:
            pairs.append((s2d(row[0]), float(row[1])))
        except ValueError:
            pass
    s = Series(pairs, lag_days=lag_days, avail=avail, name=series_id)
    SOURCES[f"fred_{series_id}.csv"]["last_obs"] = d2s(s.last()[0]) if len(s) else None
    return s


def yahoo(symbol: str, max_age_h: float = 6, start: str = "2000-01-01") -> Series:
    """Daily closes from Yahoo's chart API (adjusted close when available)."""
    p1 = int(dt.datetime.fromisoformat(start).timestamp())
    p2 = int(time.time()) + 86400
    sym = urllib.request.quote(symbol, safe="")
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}"
           f"&interval=1d&events=div,split&includeAdjustedClose=true")
    name = "yahoo_" + symbol.replace("^", "").replace("=", "_").replace("-", "_") + ".json"

    def _val(b):
        j = json.loads(b)
        if not j["chart"]["result"]:
            raise ValueError("empty")
    b = cached(name, url, max_age_h, validate=_val)
    r = json.loads(b)["chart"]["result"][0]
    ts = r.get("timestamp") or []
    ind = r["indicators"]
    closes = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    off = r["meta"].get("gmtoffset", 0)
    pairs = []
    for t, c in zip(ts, closes):
        if c is None:
            continue
        pairs.append((dt.datetime.utcfromtimestamp(t + off).date(), c))
    # dedupe by date (keep last)
    dd = {}
    for d, c in pairs:
        dd[d] = c
    s = Series(sorted(dd.items()), lag_days=0, name=symbol)
    SOURCES[name]["last_obs"] = d2s(s.last()[0]) if len(s) else None
    return s


# ---------------------------------------------------------------- stats
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def pct_rank(hist, x):
    """Share of hist <= x (0..1). Expanding-window percentile when hist is the past only."""
    h = [v for v in hist if v is not None]
    if not h or x is None:
        return None
    return sum(1 for v in h if v <= x) / len(h)


def ema(xs, n):
    a = 2 / (n + 1)
    out, e = [], None
    for x in xs:
        if x is None:
            out.append(e)
            continue
        e = x if e is None else a * x + (1 - a) * e
        out.append(e)
    return out


def corr(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    xs, ys = zip(*pairs)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in pairs) / (sx * sy)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)
