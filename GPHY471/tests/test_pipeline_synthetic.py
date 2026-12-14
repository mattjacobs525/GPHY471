"""End-to-end check of the snow-gain-day pipeline against synthetic data with known storms."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gallatin import snotel, snowdays  # noqa: E402
from gallatin.config import load_config  # noqa: E402
from synthetic import make_payloads  # noqa: E402


def run(seed):
    cfg = load_config()
    payloads, truth = make_payloads(cfg, seed=seed, first="1998-10-01", last="2004-04-15")
    wides = {sid: snotel.long_to_wide(snotel.parse_data_response(p)) for sid, p in payloads.items()}
    clean, _ = snowdays.qc_panel(snotel.build_panel(wides), cfg)
    dswe = snowdays.daily_swe_change(clean)
    return cfg, snowdays.regional_snow_gain(dswe, cfg), truth["storm_mm"]


def test_recovers_known_storms_with_no_time_shift_and_few_false_alarms():
    for seed in (1, 2):
        _, gain, storm = run(seed)
        det = gain["snow_gain_day"].fillna(False).astype(bool)
        s = storm.reindex(det.index)
        big = s >= 20
        assert det[big].mean() > 0.95                      # big storms found on the right day
        assert det.shift(1, fill_value=False)[big].mean() < 0.3   # ...and not one day late
        assert det.shift(-1, fill_value=False)[big].mean() < 0.3  # ...or one day early
        assert det[s == 0].mean() < 0.01                   # quiet days are not flagged


def test_station_count_changes_are_reflected_not_hidden():
    cfg, gain, _ = run(3)
    by_w = gain["n_reporting"].groupby(gain["winter"]).max()
    assert by_w[1999] == 9 and by_w[2000] == 10            # Sacajawea joins in Sep 1999
