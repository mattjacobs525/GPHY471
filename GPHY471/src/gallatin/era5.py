"""ERA5 access and daily compositing (proposal methods step 2, data side only).

Primary route: Copernicus CDS API with server-side subsetting (area + 1-degree grid +
3 pressure levels + 6-hourly). That keeps a full 36-winter pull to a few hundred MB.
Anonymous Google ARCO-ERA5 (0.25 degree, global, chunked by hour) is used only as a
small independent probe/cross-check, NOT for bulk download.

STATUS: written without live access to either service. scripts/00_access_test.py exercises
every call on one winter and reports what the services actually return.
Requires a free CDS account, ~/.cdsapirc, and acceptance of the ERA5 licence on the
dataset page (otherwise the API returns a licence error).
"""
from __future__ import annotations

import calendar
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import winter_bounds

SHORT_TO_LONG = {
    "z": "geopotential",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "q": "specific_humidity",
}
DATASET = "reanalysis-era5-pressure-levels"


# ----------------------------------------------------------------------------- request plan
def winter_requests(winter: int, cfg: dict) -> list[dict]:
    """Month-sized CDS requests covering one winter.

    SNOTEL day D spans [D 08Z, D+1 08Z), so the 31 Mar window needs the 00Z and 06Z
    fields of 1 April: one extra single-day request.
    """
    start, end = winter_bounds(winter, cfg)
    reqs = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        ndays = calendar.monthrange(y, m)[1]
        reqs.append({"year": y, "month": m, "days": [f"{d:02d}" for d in range(1, ndays + 1)]})
        m += 1
        if m == 13:
            y, m = y + 1, 1
    nxt = end + pd.Timedelta(days=1)
    reqs.append({"year": nxt.year, "month": nxt.month, "days": [f"{nxt.day:02d}"]})
    return reqs


def _grid_value(cfg: dict):
    """1-degree grid, spelled as a list [1.0, 1.0] or as the string '1.0/1.0'. Copernicus has been seen to
    reject one spelling with a (misleading) 'cost limits exceeded' error, so the downloader can switch."""
    g = float(cfg["era5"]["grid_deg"])
    return f"{g}/{g}" if grid_syntax(cfg) == "string" else [g, g]


def cds_request_body(cfg: dict, year: int, month: int, days: list[str]) -> dict:
    e = cfg["era5"]
    d = e["domain"]
    return {
        "product_type": ["reanalysis"],
        "variable": e["variables"],
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": days,
        "time": [f"{h:02d}:00" for h in e["hours_utc"]],
        "pressure_level": [str(p) for p in e["levels_hpa"]],
        "data_format": data_format(cfg),
        "download_format": "unarchived",
        "area": [d["north"], d["west"], d["south"], d["east"]],  # N, W, S, E
        "grid": _grid_value(cfg),
    }


def data_format(cfg: dict) -> str:
    """'grib' (default: Copernicus allows ~30x bigger GRIB requests than NetCDF) or 'netcdf'."""
    return cfg["era5"].get("format", "grib")


def file_ext(cfg: dict) -> str:
    return ".grib" if data_format(cfg) == "grib" else ".nc"


def month_path(cfg: dict, year: int, month: int, days: list[str] | None = None) -> Path:
    tag = f"{year}{month:02d}" + ("" if days is None or len(days) > 1 else f"d{days[0]}")
    return Path(cfg["_root"]) / "data" / "raw" / "era5" / f"pl_{tag}{file_ext(cfg)}"


def download_request(cfg: dict, req: dict, client=None, force: bool = False) -> Path:
    """Download one month-sized request. Resumable: existing files are skipped."""
    out = month_path(cfg, req["year"], req["month"], req["days"])
    if out.exists() and out.stat().st_size > 0 and not force:
        return out
    if client is None:
        import cdsapi

        client = cdsapi.Client()
    tmp = out.with_name(out.name + ".part")
    client.retrieve(DATASET, cds_request_body(cfg, req["year"], req["month"], req["days"]), str(tmp))
    os.replace(tmp, out)
    return out


def download_winter(winter: int, cfg: dict, client=None, force: bool = False) -> list[Path]:
    return [download_request(cfg, r, client, force) for r in winter_requests(winter, cfg)]


# ----------------------------------------------------------------------------- bulk plan (crunch-friendly)
class RequestTooLarge(Exception):
    """Copernicus refused the request because it exceeds its per-request cost limit."""


FIELDS_PER_DAY = 60          # 4 snapshots x 5 variables x 3 levels


def n_days(req: dict) -> int:
    """Calendar days a request really covers (31 April or 30 February do not exist and cost nothing)."""
    total = 0
    for y in req["years"]:
        for m in req["months"]:
            last = calendar.monthrange(y, m)[1]
            total += sum(1 for d in req["days"] if int(d) <= last)
    return total


def n_fields(req: dict) -> int:
    return n_days(req) * FIELDS_PER_DAY


# Copernicus' costing service (measured 2026-12-10 with `03_download_era5.py --costs`): every field costs 2 units
# in GRIB and 12 in NetCDF, and a request is refused above 60,000 units.
COST_PER_FIELD = {"grib": 2.0, "netcdf": 12.0}
COST_LIMIT = 60000.0


def cost_limit(cfg: dict) -> float:
    return float(cfg["era5"].get("cost_limit", COST_LIMIT))


def est_cost(cfg: dict, req: dict) -> float:
    per = cfg["era5"].get("cost_per_field", COST_PER_FIELD)[data_format(cfg)]
    return n_fields(req) * float(per)


def max_chunk_years(cfg: dict) -> int:
    """Most calendar years (months 1,2,3,11,12) one request may hold while staying under 97% of the cost limit."""
    per_year = 151.25 * FIELDS_PER_DAY * float(cfg["era5"].get("cost_per_field", COST_PER_FIELD)[data_format(cfg)])
    return int(0.97 * cost_limit(cfg) // per_year)


def bulk_requests(cfg: dict) -> list[dict]:
    """The whole study period as a short list of requests.

    plan 'chunks' (default, with GRIB): a few big requests, as many calendar years each as the cost limit allows (3). GRIB requests may be
    far larger than NetCDF ones, and Copernicus queues every request for a long time, so few big requests beat
    many small ones. plan 'months': one NetCDF request per calendar month (~181), the slow fallback.

    Winter w = Nov-Dec of w-1 and Jan-Mar of w. A request is a years x months x days product, so calendar
    years first-1 .. last-1 are fetched with months {1,2,3,11,12} (a few unneeded Jan-Mar fields of the first
    year), and Jan-Mar of the last year separately (Nov-Dec of that year lie after the study period).
    The 31 March SNOTEL day needs the 00Z/06Z fields of 1 April: the small 'apr01' request. Newest first.
    A request that Copernicus refuses as too large is halved automatically (see download_one).
    """
    s = cfg["season"]
    first, last = s["first_winter"], s["last_winter"]
    days = [f"{d:02d}" for d in range(1, 32)]
    reqs = [{"tag": "apr01", "years": list(range(first, last + 1)), "months": [4], "days": ["01"]}]
    if cfg["era5"].get("plan", "chunks") == "months":
        for w in range(last, first - 1, -1):
            for y, m in ((w, 3), (w, 2), (w, 1), (w - 1, 12), (w - 1, 11)):
                reqs.append({"tag": f"ym{y}-{m:02d}", "years": [y], "months": [m], "days": list(days)})
        return reqs
    reqs.append({"tag": f"y{last}", "years": [last], "months": [1, 2, 3], "days": list(days)})
    n = max(1, min(int(cfg["era5"].get("chunk_calendar_years", 3)), max_chunk_years(cfg) or 1))
    years = list(range(first - 1, last))                      # 1990 .. last-1
    i = len(years)
    while i > 0:
        c = years[max(0, i - n):i]
        reqs.append({"tag": f"y{c[0]}-{c[-1]}" if len(c) > 1 else f"y{c[0]}", "years": c,
                     "months": [1, 2, 3, 11, 12], "days": list(days)})
        i -= n
    return reqs


def bulk_body(cfg: dict, req: dict) -> dict:
    body = cds_request_body(cfg, req["years"][0], req["months"][0], req["days"])
    body["year"] = [str(y) for y in req["years"]]
    body["month"] = [f"{m:02d}" for m in req["months"]]
    body["day"] = list(req["days"])
    return body


def bulk_path(cfg: dict, tag: str) -> Path:
    return Path(cfg["_root"]) / "data" / "raw" / "era5" / f"pl_{tag}{file_ext(cfg)}"


def split_marker(cfg: dict, tag: str) -> Path:
    return Path(cfg["_root"]) / "data" / "raw" / "era5" / f"pl_{tag}.split"


def is_done(cfg: dict, tag: str) -> bool:
    f = bulk_path(cfg, tag)
    return (f.exists() and f.stat().st_size > 0) or split_marker(cfg, tag).exists()


def split_request(req: dict) -> list[dict]:
    """Halve a refused request: by years first, then months, then days."""
    for key in ("years", "months", "days"):
        vals = req[key]
        if len(vals) > 1:
            h = (len(vals) + 1) // 2
            return [{**req, "tag": req["tag"] + ".a", key: vals[:h]}, {**req, "tag": req["tag"] + ".b", key: vals[h:]}]
    raise RequestTooLarge(f"{req['tag']}: even a single day was refused")


QUEUE_FULL_PHRASES = ("maximum number queued requests", "queued requests for this dataset", "temporarily limited",
                      "too many queued", "number of api queued requests")


def _classify(exc: Exception) -> str:
    msg = str(exc).lower()
    if any(k in msg for k in QUEUE_FULL_PHRASES):
        return "queue_full"
    if "cost limits exceeded" in msg or "too large" in msg or "reduce your selection" in msg:
        return "too_large"
    if any(k in msg for k in ("licence", "license", "not accepted", "401", "unauthorized", "authentication", "invalid key", "no such dataset")):
        return "permanent"
    return "transient"


def _limits_file(cfg: dict) -> Path:
    return Path(cfg["_root"]) / "data" / "raw" / "era5" / "_limits.json"


def _read_limits(cfg: dict) -> dict:
    import json

    f = _limits_file(cfg)
    return json.loads(f.read_text()) if f.exists() else {}


def _write_limits(cfg: dict, **kw) -> None:
    import json

    d = _read_limits(cfg); d.update(kw)
    _limits_file(cfg).write_text(json.dumps(d))


def smallest_refused(cfg: dict) -> int:
    """Smallest request size (in fields) Copernicus has refused so far; anything this big is split first."""
    return int(_read_limits(cfg).get("smallest_refused_fields", 10 ** 9))


def grid_syntax(cfg: dict) -> str:
    return _read_limits(cfg).get("grid_syntax") or cfg["era5"].get("grid_syntax", "list")


# ----------------------------------------------------------------------------- re-attaching to existing requests
JOB_MATCH_KEYS = ("product_type", "data_format", "variable", "pressure_level", "year", "month", "day", "time", "area")


def _norm_values(key: str, v) -> list[str]:
    """Comparable form of a request value ('01' == 1 == 1.0; lists sorted, except the area which is ordered)."""
    items = list(v) if isinstance(v, (list, tuple)) else [v]
    out = []
    for x in items:
        try:
            out.append(f"{float(x):g}")
        except (TypeError, ValueError):
            out.append(str(x).strip())
    return out if key == "area" else sorted(out)


def same_request(a: dict, b: dict) -> bool:
    """True when two Copernicus request bodies ask for the same data (what, when, where, format)."""
    return all(_norm_values(k, a.get(k, [])) == _norm_values(k, b.get(k, [])) for k in JOB_MATCH_KEYS)


def find_job(client, body: dict, max_jobs: int = 60):
    """Newest job of this account that is queued, running or finished and asked for exactly `body`; else None.

    Failed/rejected/deleted jobs are ignored. Used so that re-running the download after an interruption
    attaches to the requests already waiting on Copernicus instead of queueing duplicates (which would
    also hit the 2-queued-requests cap).
    """
    jobs = client.get_jobs(status=["running", "accepted", "successful"], sortby="-created", limit=max_jobs)
    seen = 0
    while jobs is not None and seen < max_jobs:
        for rid in jobs.request_ids:
            seen += 1
            remote = client.get_remote(rid)
            if same_request(remote.request, body):
                return remote
            if seen >= max_jobs:
                break
        jobs = jobs.next if seen < max_jobs else None
    return None


def _ecmwf_client():
    import cdsapi.api as capi
    from ecmwf.datastores import Client

    url, key, verify = capi.get_url_key_verify(None, None, None)
    return Client(url=url, key=key, verify=bool(verify))


def list_jobs_report(cfg: dict, log=print) -> None:
    """Show this account's queued/running/finished jobs and which planned request each one matches (no changes)."""
    client = _ecmwf_client()
    plan = [(r["tag"], bulk_body(cfg, r)) for r in bulk_requests(cfg)]
    jobs = client.get_jobs(status=["running", "accepted", "successful"], sortby="-created", limit=60)
    n = 0
    while jobs is not None and n < 60:
        for rid in jobs.request_ids:
            n += 1
            remote = client.get_remote(rid)
            req = remote.request
            tag = next((t for t, b in plan if same_request(req, b)), None)
            yrs = _norm_values("year", req.get("year", []))
            log(f"  {rid[:8]}  {remote.status:10s} created {remote.created_at:%Y-%m-%d %H:%M}  years {yrs[0] if yrs else '?'}-{yrs[-1] if yrs else '?'}"
                f"  months {','.join(_norm_values('month', req.get('month', [])))}  -> {tag or 'no planned request matches'}")
        jobs = jobs.next
    if n == 0:
        log("  (no queued, running or finished jobs)")


def download_one(cfg: dict, req: dict, client_factory=None, retries: int = 3, sleep=None, force: bool = False,
                 log=print, max_queue_wait_s: float = 12 * 3600, job_finder=None) -> list[str]:
    """Download one request, halving it when Copernicus says it is too large. Resumable.

    Returns the tags of the files that make up this request. A refusal for size is immediate (nothing
    is queued), so splitting costs almost nothing. When Copernicus says its queue is full we wait and retry
    (up to max_queue_wait_s) without using up attempts; Copernicus allows only 2 queued requests per account. Transient network errors are retried with backoff;
    licence/authentication problems stop at once with the real message.

    Before submitting, it looks for a request of this account on Copernicus that already asks for the same data
    (queued, running or finished) and attaches to it, so an interrupted run never queues duplicates. This lookup
    only happens in a real run (no client_factory given) unless `job_finder(body)` is passed (tests).
    """
    import random
    import time

    sleep = sleep or time.sleep
    tag = req["tag"]
    if not force and is_done(cfg, tag):
        return [tag]
    pieces = None
    if n_fields(req) >= smallest_refused(cfg) or est_cost(cfg, req) > cost_limit(cfg):
        pieces = split_request(req)                    # known to be too big (learned, or over the cost limit): split before asking
    else:
        out = bulk_path(cfg, tag)
        if client_factory is None:
            import cdsapi

            client_factory = lambda: cdsapi.Client(quiet=True)  # noqa: E731
            if job_finder is None:
                job_finder = lambda body: find_job(_ecmwf_client(), body)  # noqa: E731
        last, waited, attempt, n_waits = None, 0.0, 0, 0
        while attempt < retries:
            try:
                tmp = out.with_name(out.name + ".part")
                body = bulk_body(cfg, req)
                remote = None
                if job_finder is not None:
                    try:
                        remote = job_finder(body)
                    except Exception as exc:  # noqa: BLE001
                        log(f"  {tag}: could not look for an existing request ({type(exc).__name__}); submitting normally")
                if remote is not None:
                    log(f"  {tag}: attaching to the request already on Copernicus (job {str(remote.request_id)[:8]}, {remote.status})")
                    try:
                        remote.download(str(tmp))
                        os.replace(tmp, out)
                        return [tag]
                    except Exception as exc:  # noqa: BLE001
                        log(f"  {tag}: the existing request could not be used ({type(exc).__name__}: {str(exc)[:120]}); submitting a new one")
                        job_finder = None
                client_factory().retrieve(DATASET, body, str(tmp))
                os.replace(tmp, out)
                return [tag]
            except Exception as exc:  # noqa: BLE001
                kind = _classify(exc)
                if kind == "queue_full":
                    n_waits += 1
                    if waited > max_queue_wait_s:
                        raise RuntimeError(f"{tag}: Copernicus queue stayed full for {waited / 3600:.1f} h") from exc
                    if n_waits == 1 or n_waits % 5 == 0:
                        log(f"  {tag}: Copernicus queue is full, waiting to retry (waited {waited / 60:.0f} min so far)")
                    pause = 150 + random.random() * 150
                    sleep(pause)
                    waited += pause
                    continue
                if kind == "too_large":
                    if len(req["years"]) == 1 and len(req["months"]) == 1 and len(req["days"]) <= 2 \
                            and grid_syntax(cfg) == "list":
                        # even one or two days were refused: maybe the 1-degree grid spelling is the problem
                        log(f"  {tag}: tiny request refused; retrying with the grid written as '1.0/1.0'")
                        _write_limits(cfg, grid_syntax="string", smallest_refused_fields=10 ** 9)
                        return download_one(cfg, req, client_factory, retries, sleep, force, log, max_queue_wait_s, job_finder)
                    _write_limits(cfg, smallest_refused_fields=min(smallest_refused(cfg), n_fields(req)))
                    pieces = split_request(req)
                    log(f"  {tag}: too large for Copernicus ({n_fields(req)} fields), splitting in two")
                    break
                if kind == "permanent":
                    raise
                last = exc
                attempt += 1
                sleep(30 * attempt)
        if pieces is None:
            raise RuntimeError(f"{tag} failed after {retries} attempts: {last}")
    tags = []
    for child in pieces:
        tags += download_one(cfg, child, client_factory, retries, sleep, force, log, max_queue_wait_s, job_finder)
    split_marker(cfg, tag).write_text("\n".join(tags))
    return tags


def download_bulk(cfg: dict, workers: int = 2, only_tags: list[str] | None = None, force: bool = False) -> dict:
    """Run all requests with a few in flight at once. Returns {tag: 'ok' | error string}."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    reqs = [r for r in bulk_requests(cfg) if not only_tags or r["tag"] in only_tags]
    status = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_one, cfg, r, None, 3, None, force): r["tag"] for r in reqs}
        for f in as_completed(futs):
            tag = futs[f]
            try:
                n = len(f.result())
                status[tag] = "ok"
                note = "" if n == 1 else f" (in {n} pieces)"
            except Exception as exc:  # noqa: BLE001
                status[tag], note = f"FAILED: {exc}", ""
            print(f"[{sum(v == 'ok' for v in status.values())}/{len(reqs)} done] {tag}: {status[tag]}{note}", flush=True)
            if status[tag] != "ok" and _classify(Exception(status[tag])) == "permanent":
                print("  This is a login/licence problem, not a size problem. Stopping.", flush=True)
                for g in futs:
                    g.cancel()
                break
    return status


def raw_files(cfg: dict) -> list[Path]:
    d = Path(cfg["_root"]) / "data" / "raw" / "era5"
    return sorted(list(d.glob("pl_*.grib")) + list(d.glob("pl_*.nc")))


def print_cost_report(cfg: dict) -> None:
    """Ask Copernicus' costing service (nothing is queued or downloaded) how big it considers a few
    sample requests, in GRIB and NetCDF. Shows which are over the limit."""
    import copy
    import json

    import cdsapi.api as capi
    from ecmwf.datastores import Client

    url, key, verify = capi.get_url_key_verify(None, None, None)
    client = Client(url=url, key=key, verify=bool(verify))
    reqs = bulk_requests(cfg)
    month = {"tag": "x", "years": [2026], "months": [1], "days": [f"{d:02d}" for d in range(1, 32)]}
    one_day = {**month, "days": ["15"]}
    year5 = {"tag": "x", "years": [2021, 2022, 2023, 2024, 2025], "months": [1, 2, 3, 11, 12], "days": month["days"]}
    year6 = {**year5, "years": year5["years"] + [2020]}
    year12 = {**year5, "years": list(range(2014, 2026))}
    cases = [("1 day", one_day), ("1 month", month), ("5 calendar years", year5), ("6 calendar years", year6),
             ("12 calendar years", year12)]
    for fmt in ("grib", "netcdf"):
        for label, r in cases:
            c2 = copy.deepcopy(cfg); c2["era5"]["format"] = fmt
            try:
                out = client.estimate_costs(DATASET, bulk_body(c2, r))
                txt = json.dumps(out)[:260]
            except Exception as exc:  # noqa: BLE001
                txt = f"ERROR {type(exc).__name__}: {str(exc)[:200]}"
            print(f"- {fmt:6s} {label:18s} ({n_fields(r)} fields): {txt}", flush=True)


# ----------------------------------------------------------------------------- reading
def standardize(ds: xr.Dataset) -> xr.Dataset:
    """Normalize CDS (NetCDF or GRIB via cfgrib) and ARCO conventions: names, ERA5T merge, lon -180..180,
    lat ascending."""
    ren = {}
    if "time" in ds.dims:                                   # cfgrib: 'time' is the dimension, 'valid_time' a copy
        ds = ds.drop_vars([v for v in ("valid_time",) if v in ds.coords])
    elif "valid_time" in ds.coords or "valid_time" in ds.dims:
        ren["valid_time"] = "time"
    if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
        ren["pressure_level"] = "level"
    if "isobaricInhPa" in ds.coords or "isobaricInhPa" in ds.dims:
        ren["isobaricInhPa"] = "level"
    ds = ds.rename(ren)
    ds = ds.rename({k: v for k, v in SHORT_TO_LONG.items() if k in ds.data_vars})
    if "expver" in ds.dims:  # recent months mix ERA5 (1) and ERA5T (5): take whichever is present
        ds = ds.sel(expver=ds.expver.values[0]).combine_first(ds.sel(expver=ds.expver.values[-1]))
    ds = ds.drop_vars([v for v in ("expver", "number", "step", "surface") if v in ds.coords], errors="ignore")
    ds = ds.assign_coords(longitude=(((ds["longitude"] + 180) % 360) - 180))
    return ds.sortby("longitude").sortby("latitude").sortby("time")


def ensure_grib_reader() -> str | None:
    """Point the eccodes Python package at a local ecCodes library when the pip wheels cannot supply one
    (Macs older than macOS 13). Looks for <project>/eccodes-env (made with micromamba, see README).
    Returns the directory used, or None. Must run before eccodes is first imported."""
    if os.environ.get("ECCODES_DIR") or os.environ.get("ECCODES_HOME"):
        return os.environ.get("ECCODES_DIR") or os.environ.get("ECCODES_HOME")
    roots = [Path(os.environ["GALLATIN_ROOT"])] if os.environ.get("GALLATIN_ROOT") else []
    roots.append(Path(__file__).resolve().parents[2])
    for r in roots:
        d = r / "eccodes-env"
        if (d / "lib").is_dir():
            os.environ["ECCODES_DIR"] = str(d)
            return str(d)
    return None


def check_grib_reader() -> str:
    """Import cfgrib/eccodes and report the ecCodes version; raises a readable error otherwise."""
    used = ensure_grib_reader()
    try:
        import cfgrib  # noqa: F401
        import eccodes
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"GRIB reader not working ({type(exc).__name__}: {exc}). See README, section 'GRIB reader on older Macs'.") from exc
    return f"ecCodes {eccodes.codes_get_api_version()}" + (f" (from {used})" if used else "")


def open_one(path: Path) -> xr.Dataset:
    """Open one downloaded file (lazily) and standardize it. GRIB files need cfgrib + eccodes."""
    path = Path(path)
    if path.suffix == ".grib":
        ensure_grib_reader()
        try:
            ds = xr.open_dataset(path, engine="cfgrib")
        except ValueError as exc:
            raise RuntimeError("Reading GRIB files needs the 'cfgrib' and 'eccodes' packages: "
                               "pip install --upgrade pip && pip install cfgrib eccodes") from exc
    else:
        ds = xr.open_dataset(path)
    return standardize(ds)


def open_each(cfg: dict) -> list[xr.Dataset]:
    """Every downloaded file as its own lazily-read dataset (no concatenation, so memory stays small)."""
    files = raw_files(cfg)
    if not files:
        raise SystemExit("No ERA5 files in data/raw/era5. Run scripts/03_download_era5.py first.")
    return [open_one(f) for f in files]


def open_files(paths: list[Path]) -> xr.Dataset:
    parts = [open_one(p) for p in paths]
    ds = xr.concat(parts, dim="time") if len(parts) > 1 else parts[0]
    ds = ds.sortby("time")
    dup = ds.get_index("time").duplicated()
    return ds.isel(time=~dup) if dup.any() else ds


# ----------------------------------------------------------------------------- SNOTEL-day alignment
def snotel_day_labels(times, offset_hours: int = 8) -> pd.DatetimeIndex:
    """Map each ERA5 valid time (UTC) to the SNOTEL (PST, END-referenced) day it falls in.

    SNOTEL day D = [D 08:00Z, D+1 08:00Z). 12Z, 18Z of D and 00Z, 06Z of D+1 -> D.
    """
    return (pd.DatetimeIndex(times) - pd.Timedelta(hours=offset_hours)).floor("D")


def daily_composites(ds: xr.Dataset, cfg: dict) -> xr.Dataset:
    """Mean of the snapshots inside each SNOTEL day. Days missing any snapshot are dropped."""
    e = cfg["era5"]
    labels = snotel_day_labels(ds["time"].values, e["window_offset_hours"])
    counts = pd.Series(1, index=labels).groupby(level=0).sum()
    keep = counts.index[counts == len(e["hours_utc"])]
    ds = ds.assign_coords(date=("time", labels))
    ds = ds.isel(time=np.isin(labels, keep))
    if ds.sizes["time"] == 0:
        # No SNOTEL day has all its snapshots (e.g. a winter for which only the 1-April file has been downloaded):
        # return an empty result (zero dates) instead of failing in groupby.
        return ds.drop_vars("date").rename({"time": "date"}).assign_coords(date=pd.DatetimeIndex([]))
    out = ds.groupby("date").mean("time")
    return out


# ----------------------------------------------------------------------------- checks
def validate_subset(ds: xr.Dataset, cfg: dict, winter: int) -> dict:
    """Facts the access test reports and asserts on a downloaded winter."""
    e = cfg["era5"]
    d = e["domain"]
    n_lat = int(round((d["north"] - d["south"]) / e["grid_deg"])) + 1
    n_lon = int(round((d["east"] - d["west"]) / e["grid_deg"])) + 1
    start, end = winter_bounds(winter, cfg)
    expected_snapshots = ((end - start).days + 1 + 1) * len(e["hours_utc"])
    res = {
        "variables": sorted(ds.data_vars),
        "levels": [int(x) for x in ds["level"].values],
        "n_lat": int(ds.sizes["latitude"]),
        "n_lon": int(ds.sizes["longitude"]),
        "expected_n_lat": n_lat,
        "expected_n_lon": n_lon,
        "n_times": int(ds.sizes["time"]),
        "expected_n_times": expected_snapshots,
        "time_min": str(pd.Timestamp(ds["time"].values.min())),
        "time_max": str(pd.Timestamp(ds["time"].values.max())),
        "nan_fraction": {v: float(np.isnan(ds[v]).mean()) for v in ds.data_vars},
    }
    res["ok_shape"] = (res["n_lat"], res["n_lon"], res["n_times"]) == (n_lat, n_lon, expected_snapshots)
    res["ok_vars"] = set(e["variables"]) == {SHORT_TO_LONG.get(v, v) for v in res["variables"]} or set(
        e["variables"]
    ) <= set(res["variables"])
    return res


# ----------------------------------------------------------------------------- ARCO probe
def open_arco(cfg: dict) -> xr.Dataset:
    return xr.open_zarr(cfg["era5"]["arco_path"], chunks=None, storage_options={"token": "anon"})


def arco_point(ds: xr.Dataset, times, var: str, level: int, lat: float, lon: float) -> pd.Series:
    """Value of one variable at the nearest 0.25-degree grid point, for a few times only."""
    lon360 = lon % 360
    sub = ds[var].sel(level=level, latitude=lat, longitude=lon360, method="nearest").sel(time=list(times))
    return sub.to_series()
