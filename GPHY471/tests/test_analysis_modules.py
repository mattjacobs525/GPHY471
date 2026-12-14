"""Unit tests for the ERA5 download plan, storm-type selection, linkage maths, trends and case study."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gallatin import era5, link, regimes, trends  # noqa: E402
n_ = int
from gallatin.config import load_config  # noqa: E402


def _covered_months(reqs):
    """All (year, month) pairs requested (apr01 reported separately)."""
    seen = []
    for r in reqs:
        if r["tag"] == "apr01":
            continue
        seen += [(y, m) for y in r["years"] for m in r["months"]]
    return seen


def test_chunk_plan_covers_every_winter_month_and_is_small():
    cfg = load_config()
    reqs = era5.bulk_requests(cfg)
    first, last = cfg["season"]["first_winter"], cfg["season"]["last_winter"]
    assert len(reqs) <= 16 and reqs[0]["tag"] == "apr01" and reqs[1]["tag"] == f"y{last}"
    assert reqs[0]["months"] == [4] and reqs[0]["days"] == ["01"] and len(reqs[0]["years"]) == last - first + 1
    have = set(_covered_months(reqs))
    needed = {(w, m) for w in range(first, last + 1) for m in (1, 2, 3)} | {(w - 1, m) for w in range(first, last + 1) for m in (11, 12)}
    assert needed <= have
    assert not any(y == last and m in (11, 12) for y, m in have)       # nothing after the study period
    assert len(_covered_months(reqs)) == len(have)                      # and nothing requested twice
    assert all(era5.est_cost(cfg, r) <= era5.cost_limit(cfg) for r in reqs)   # no request is over Copernicus' cost limit
    assert era5.max_chunk_years(cfg) == 3 and max(len(r['years']) for r in reqs if r['tag'] != 'apr01') == 3


def test_month_plan_covers_every_winter_month_exactly_once():
    cfg = load_config()
    cfg["era5"]["plan"] = "months"
    reqs = era5.bulk_requests(cfg)
    first, last = cfg["season"]["first_winter"], cfg["season"]["last_winter"]
    n_w = last - first + 1
    assert len(reqs) == 5 * n_w + 1
    seen = _covered_months(reqs)
    expected = [(w, m) for w in range(first, last + 1) for m in (1, 2, 3)] + \
               [(w - 1, m) for w in range(first, last + 1) for m in (11, 12)]
    assert sorted(seen) == sorted(expected) and len(seen) == len(set(seen))
    assert reqs[1]["tag"] == f"ym{last}-03"


def test_bulk_body_has_all_requested_dimensions():
    cfg = load_config()
    body = era5.bulk_body(cfg, era5.bulk_requests(cfg)[2])
    assert body["pressure_level"] == ["500", "700", "850"] and body["time"] == ["00:00", "06:00", "12:00", "18:00"]
    assert body["area"] == [60.0, -150.0, 30.0, -90.0] and body["data_format"] == "grib"
    assert body["year"] == [str(y) for y in era5.bulk_requests(cfg)[2]["years"]] and body["month"] == ["01", "02", "03", "11", "12"]
    cfg["era5"]["format"] = "netcdf"
    assert era5.bulk_body(cfg, era5.bulk_requests(cfg)[2])["data_format"] == "netcdf"


class _FakeClient:
    """Pretends to be Copernicus: refuses any request with more than `max_fields` fields (its cost limit)."""
    def __init__(self, max_fields, log):
        self.max_fields, self.log = max_fields, log

    def retrieve(self, dataset, body, target):
        n = len(body["year"]) * len(body["month"]) * len(body["day"]) * era5.FIELDS_PER_DAY
        if n > self.max_fields:
            self.log.append(("refused", n))
            raise Exception("403 Client Error: Forbidden for url: x\ncost limits exceeded\nYour request is too large, please reduce your selection.")
        self.log.append(("ok", n, [(y, m, d) for y in body["year"] for m in body["month"] for d in body["day"]]))
        Path(target).write_bytes(b"x")


def _tmp_cfg(tmp_path):
    cfg = load_config()
    cfg["_root"] = tmp_path
    (tmp_path / "data/raw/era5").mkdir(parents=True)
    return cfg


def test_download_splits_refused_requests_and_covers_every_day_once(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    log = []
    req = era5.bulk_requests(cfg)[2]                                  # a multi-year chunk
    want = sorted((str(y), f"{m:02d}", d) for y in req["years"] for m in req["months"] for d in req["days"])
    tags = era5.download_one(cfg, req, client_factory=lambda: _FakeClient(10_000, log), sleep=lambda s: None, log=lambda *a: None)
    got = sorted(t for e in log if e[0] == "ok" for t in e[2])
    assert got == want                                                 # every year-month-day exactly once
    assert all(e[1] <= 10_000 for e in log if e[0] == "ok") and len(tags) == sum(e[0] == "ok" for e in log)
    assert era5.is_done(cfg, req["tag"])
    log.clear()                                                         # a second run needs no new downloads
    era5.download_one(cfg, req, client_factory=lambda: _FakeClient(10_000, log), sleep=lambda s: None, log=lambda *a: None)
    assert log == []


def test_later_requests_start_at_the_size_learned_from_earlier_refusals(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    reqs = era5.bulk_requests(cfg)
    log1, log2 = [], []
    era5.download_one(cfg, reqs[2], lambda: _FakeClient(10_000, log1), sleep=lambda s: None, log=lambda *a: None)
    era5.download_one(cfg, reqs[3], lambda: _FakeClient(10_000, log2), sleep=lambda s: None, log=lambda *a: None)
    assert sum(e[0] == "refused" for e in log1) >= 2
    assert sum(e[0] == "refused" for e in log2) == 0                    # no wasted oversize attempts the second time


def test_licence_errors_are_not_retried_and_transient_errors_are(tmp_path):
    import pytest

    cfg = _tmp_cfg(tmp_path)
    calls = []

    class Licence:
        def retrieve(self, *a):
            calls.append(1); raise Exception("403 required licences not accepted")

    with pytest.raises(Exception, match="licences"):
        era5.download_one(cfg, era5.bulk_requests(cfg)[1], lambda: Licence(), sleep=lambda s: None)
    assert len(calls) == 1
    flaky = {"n": 0}

    class Flaky:
        def retrieve(self, dataset, body, target):
            flaky["n"] += 1
            if flaky["n"] < 3:
                raise ConnectionError("connection reset")
            Path(target).write_bytes(b"x")

    req = era5.bulk_requests(cfg)[2]
    assert era5.download_one(cfg, req, lambda: Flaky(), sleep=lambda s: None) == [req["tag"]]


def test_full_queue_is_waited_out_not_counted_as_a_failure(tmp_path):
    import pytest

    cfg = _tmp_cfg(tmp_path)
    msg = ("400 Client Error: Bad Request: The job has been rejected. Maximum number queued requests for this "
           "dataset has been reached. Please configure your scripts to request data sequentially")
    assert era5._classify(Exception(msg)) == "queue_full"
    n, sleeps = {"n": 0}, []

    class Busy:
        def retrieve(self, dataset, body, target):
            n["n"] += 1
            if n["n"] <= 7:                                              # more refusals than the 3 normal attempts
                raise Exception(msg)
            Path(target).write_bytes(b"x")

    req = era5.bulk_requests(cfg)[2]
    assert era5.download_one(cfg, req, lambda: Busy(), sleep=sleeps.append, log=lambda *a: None) == [req["tag"]]
    assert n["n"] == 8 and len(sleeps) == 7 and all(150 <= x <= 300 for x in sleeps)

    class Forever:
        def retrieve(self, *a):
            raise Exception(msg)

    with pytest.raises(RuntimeError, match="queue stayed full"):
        era5.download_one(cfg, era5.bulk_requests(cfg)[3], lambda: Forever(), sleep=lambda s: None,
                          log=lambda *a: None, max_queue_wait_s=600)


def test_choose_k_prefers_stable_then_best_separated():
    scan = pd.DataFrame({"silhouette": [0.50, 0.40, 0.55, 0.30]}, index=pd.Index([3, 4, 5, 6], name="k"))
    stab = pd.Series([0.99, 1.0, 0.70, 0.60], index=[3, 4, 5, 6])
    assert regimes.choose_k(scan, stab, 0.03) == 3               # 3 and 4 are both stable; 3 separates better
    assert regimes.choose_k(scan, pd.Series([0.2, 1.0, 0.99, 0.6], index=[3, 4, 5, 6]), 0.03) == 5


def test_order_by_size_is_descending():
    lab = np.array([2, 2, 2, 0, 0, 1])
    assert list(np.bincount(regimes.order_by_size(lab))) == [3, 2, 1]


def test_case_study_decomposition_is_exact():
    rng = np.random.default_rng(0)
    w = list(range(2001, 2012))
    days = pd.DataFrame(rng.integers(5, 40, (11, 3)), index=w, columns=[0, 1, 2])
    acc = pd.DataFrame(days.values * rng.uniform(1, 6, (11, 3)), index=w, columns=[0, 1, 2])
    days.loc[2011, 1] = 0; acc.loc[2011, 1] = 0.0                # a type that never occurred
    cs = trends.case_study(days, acc, 2011)
    assert np.allclose(cs["frequency_effect_mm"] + cs["yield_effect_mm"], cs["total_shortfall_mm"])
    assert cs.loc[1, "yield_effect_mm"] == 0 and cs.loc[1, "frequency_effect_mm"] < 0


def test_trend_row_detects_planted_trend_and_ignores_noise():
    rng = np.random.default_rng(1)
    idx = np.arange(1991, 2027)
    up = pd.Series(0.5 * (idx - 1991) + rng.normal(0, 2, len(idx)), index=idx)
    flat = pd.Series(rng.normal(0, 2, len(idx)), index=idx)
    r1, r2 = trends.trend_row(up, "up"), trends.trend_row(flat, "flat")
    assert r1["p_mk"] < 0.001 and abs(r1["theil_sen_per_winter"] - 0.5) < 0.1
    assert r2["p_mk"] > 0.05


def test_bh_fdr_matches_hand_calculation_and_keeps_nan():
    p = pd.Series([0.01, 0.04, 0.03, np.nan, 0.50])
    q = trends.bh_fdr(p)
    assert np.isnan(q[3])
    assert np.allclose(q[[0, 2, 1, 4]].values, [0.04, 0.0533333, 0.0533333, 0.5], atol=1e-6)


def test_type_table_shares_sum_to_100_and_probabilities_are_right():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2000-11-01", "2004-03-31")
    dates = dates[(dates.month >= 11) | (dates.month <= 3)]
    t = rng.integers(0, 3, len(dates))
    gain = (rng.random(len(dates)) < np.array([0.8, 0.3, 0.0])[t])
    df = pd.DataFrame({"type": t, "snow_gain_day": pd.array(gain, dtype="boolean"),
                       "accum_mm": np.where(gain, 5.0, 0.0), "tavg_c": -3.0}, index=dates)
    df["winter"] = dates.year + (dates.month >= 11)
    tab = link.type_table(df, n_boot=200)
    assert abs(tab["share_of_total_snow_pct"].sum() - 100) < 1e-6
    assert abs(tab["pct_of_days"].sum() - 100) < 1e-6
    assert tab.loc[0, "p_snow_gain_day"] > 0.7 and tab.loc[2, "p_snow_gain_day"] == 0
    assert (tab["p_ci_lo"] <= tab["p_snow_gain_day"] + 1e-9).all()


def test_grid_spelling_fallback_when_even_tiny_requests_are_refused(tmp_path):
    cfg = _tmp_cfg(tmp_path)
    bodies = []

    class GridPicky:
        def retrieve(self, dataset, body, target):
            bodies.append(body["grid"])
            if isinstance(body["grid"], list):          # pretend the list spelling is mis-costed
                raise Exception("403 cost limits exceeded Your request is too large")
            Path(target).write_bytes(b"x")

    tags = era5.download_one(cfg, era5.bulk_requests(cfg)[2], lambda: GridPicky(), sleep=lambda s: None, log=lambda *a: None)
    assert tags and isinstance(bodies[-1], str) and bodies[-1] == "1.0/1.0"
    assert era5.grid_syntax(cfg) == "string"                          # remembered for every later request


def test_hopeless_requests_raise_a_clear_error(tmp_path):
    import pytest

    cfg = _tmp_cfg(tmp_path)

    class Never:
        def retrieve(self, *a):
            raise Exception("403 cost limits exceeded Your request is too large")

    with pytest.raises(era5.RequestTooLarge):
        era5.download_one(cfg, era5.bulk_requests(cfg)[2], lambda: Never(), sleep=lambda s: None, log=lambda *a: None)
