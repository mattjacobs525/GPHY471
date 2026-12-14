"""Re-attaching to Copernicus requests that already exist (so a restarted download never queues duplicates)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import era5  # noqa: E402
from gallatin.config import load_config  # noqa: E402


def _cfg(tmp_path):
    cfg = load_config()
    cfg["_root"] = tmp_path
    (tmp_path / "data/raw/era5").mkdir(parents=True)
    return cfg


class FakeRemote:
    def __init__(self, rid, request, status="accepted", fail=None):
        self.request_id, self.request, self.status, self.fail, self.downloaded = rid, request, status, fail, []

    def download(self, target):
        if self.fail:
            raise self.fail
        Path(target).write_bytes(b"grib-bytes")
        self.downloaded.append(target)
        return target


class FakeJobs:
    def __init__(self, ids, nxt=None):
        self.request_ids, self.next = ids, nxt


class FakeClient:
    def __init__(self, remotes, page=2):
        self.remotes = {r.request_id: r for r in remotes}
        ids = [r.request_id for r in remotes]
        pages = [ids[i:i + page] for i in range(0, len(ids), page)]
        self.first = None
        for ids_ in reversed(pages):
            self.first = FakeJobs(ids_, self.first)
        self.status_asked = None

    def get_jobs(self, status=None, sortby=None, limit=None):
        self.status_asked = status
        return self.first

    def get_remote(self, rid):
        return self.remotes[rid]


def test_same_request_ignores_spelling_and_order_but_not_content(tmp_path):
    cfg = _cfg(tmp_path)
    req = era5.bulk_requests(cfg)[2]
    body = era5.bulk_body(cfg, req)
    server_copy = {**body, "month": [int(m) for m in body["month"]][::-1], "pressure_level": [int(p) for p in body["pressure_level"]][::-1],
                   "day": body["day"][::-1], "extra_server_field": "x"}
    assert era5.same_request(server_copy, body)
    assert not era5.same_request({**body, "year": body["year"][:-1]}, body)               # one year fewer
    assert not era5.same_request({**body, "data_format": "netcdf"}, body)                 # wrong format would be unreadable
    assert not era5.same_request({**body, "area": list(reversed(body["area"]))}, body)


def test_find_job_picks_the_matching_request_across_pages(tmp_path):
    cfg = _cfg(tmp_path)
    reqs = era5.bulk_requests(cfg)
    want = reqs[1]
    others = [FakeRemote(f"id{i}", era5.bulk_body(cfg, r)) for i, r in enumerate(reqs[2:6])]
    mine = FakeRemote("mine", era5.bulk_body(cfg, want), status="running")
    client = FakeClient(others + [mine])                                                  # match is on the last page
    found = era5.find_job(client, era5.bulk_body(cfg, want))
    assert found is mine and client.status_asked == ["running", "accepted", "successful"]
    assert era5.find_job(client, era5.bulk_body(cfg, reqs[8])) is None


def test_download_attaches_instead_of_submitting(tmp_path):
    cfg = _cfg(tmp_path)
    req = era5.bulk_requests(cfg)[1]
    remote = FakeRemote("abcd1234", era5.bulk_body(cfg, req))
    submitted, logs = [], []

    class Client:
        def retrieve(self, *a):
            submitted.append(a)

    tags = era5.download_one(cfg, req, lambda: Client(), sleep=lambda s: None, log=logs.append, job_finder=lambda body: remote)
    assert tags == [req["tag"]] and era5.is_done(cfg, req["tag"]) and submitted == [] and len(remote.downloaded) == 1
    assert any("attaching" in m for m in logs)


def test_unusable_existing_job_falls_back_to_a_new_request(tmp_path):
    cfg = _cfg(tmp_path)
    req = era5.bulk_requests(cfg)[1]
    expired = FakeRemote("old", era5.bulk_body(cfg, req), status="successful", fail=RuntimeError("results expired"))
    submitted = []

    class Client:
        def retrieve(self, dataset, body, target):
            submitted.append(body)
            Path(target).write_bytes(b"x")

    logs = []
    assert era5.download_one(cfg, req, lambda: Client(), sleep=lambda s: None, log=logs.append, job_finder=lambda b: expired) == [req["tag"]]
    assert len(submitted) == 1 and any("could not be used" in m for m in logs)


def test_failed_lookup_does_not_stop_the_download(tmp_path):
    cfg = _cfg(tmp_path)
    req = era5.bulk_requests(cfg)[1]
    submitted = []

    class Client:
        def retrieve(self, dataset, body, target):
            submitted.append(body)
            Path(target).write_bytes(b"x")

    def broken(body):
        raise ConnectionError("no internet")

    logs = []
    assert era5.download_one(cfg, req, lambda: Client(), sleep=lambda s: None, log=logs.append, job_finder=broken) == [req["tag"]]
    assert len(submitted) == 1 and any("could not look" in m for m in logs)


def test_tests_never_touch_the_real_service(tmp_path):
    """With a fake client_factory and no job_finder, no lookup happens (so pytest cannot reach Copernicus)."""
    cfg = _cfg(tmp_path)
    req = era5.bulk_requests(cfg)[1]
    calls = []

    class Client:
        def retrieve(self, dataset, body, target):
            calls.append(1)
            Path(target).write_bytes(b"x")

    # job_finder is only defaulted when client_factory is None; here it is given, so none is created
    era5.download_one(cfg, req, lambda: Client(), sleep=lambda s: None, log=lambda *a: None)
    assert calls == [1]


# ----------------------------------------------------------------------------- winters that only the 1-April file covers
def _fake_ds(times, seed=0):
    import numpy as np
    import pandas as pd
    import xarray as xr

    rng = np.random.default_rng(seed)
    t = pd.DatetimeIndex(times)
    return xr.Dataset({"z": (("time", "level", "latitude", "longitude"), rng.normal(size=(len(t), 2, 3, 4)))},
                      coords={"time": t, "level": [500, 850], "latitude": [40.0, 41.0, 42.0], "longitude": [-112.0, -111.0, -110.0, -109.0]})


def test_winter_covered_only_by_the_april_first_file_is_reported_missing_not_a_crash():
    import pandas as pd

    from gallatin import features

    cfg = load_config()
    # the real 1-April file holds 4 snapshots on 1 April of every year 1991..2026, so its time range overlaps every winter
    apr = _fake_ds([f"{y}-04-01 {h:02d}:00" for y in range(1991, 2027) for h in (0, 6, 12, 18)])
    assert features.load_winter_composites(cfg, 1991, [apr]) is None          # used to crash: "date must not be empty"
    empty = era5.daily_composites(apr.sel(time=slice("1991-04-01", "1991-04-01 06:00")), cfg)
    assert empty.sizes["date"] == 0

    # a winter that another file covers still works and picks up the 1-April snapshots for its last day (31 March)
    dates = pd.date_range("2012-11-01 00:00", "2013-03-31 18:00", freq="6h")
    body = _fake_ds(dates, seed=1)
    comp = features.load_winter_composites(cfg, 2013, [apr, body])
    assert comp is not None and comp.sizes["date"] == 151 and pd.Timestamp("2013-03-31") in pd.DatetimeIndex(comp["date"].values)
