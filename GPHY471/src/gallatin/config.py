"""Load study.yml and provide small helpers for winters and stations."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "study.yml"


def load_config(path: str | Path | None = None) -> dict:
    """Load study.yml. GALLATIN_ROOT redirects data/ and reports/; GALLATIN_CONFIG selects another yml (tests)."""
    path = path or os.environ.get("GALLATIN_CONFIG") or DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = Path(os.environ.get("GALLATIN_ROOT", ROOT))
    for sub in ("data/raw/snotel", "data/raw/era5", "data/raw/daymet", "data/processed", "reports"):   # created on first use
        (cfg["_root"] / sub).mkdir(parents=True, exist_ok=True)
    return cfg


IN_TO_MM = 25.4


def in_to_mm(inches: float) -> float:
    """Inches -> mm, rounded to 0.01 mm so lattice values (0.3 in -> 7.62 mm) compare exactly."""
    return round(inches * IN_TO_MM, 2)


def winter_bounds(winter: int, cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last calendar day of a winter. winter=1991 -> 1990-11-01 .. 1991-03-31."""
    s = cfg["season"]
    start = pd.Timestamp(f"{winter - 1}-{s['start_md']}")
    end = pd.Timestamp(f"{winter}-{s['end_md']}")
    return start, end


def winters(cfg: dict) -> list[int]:
    s = cfg["season"]
    return list(range(s["first_winter"], s["last_winter"] + 1))


def winter_label(dates: pd.DatetimeIndex) -> pd.Index:
    """Winter label (ending year) for each date: Nov-Dec -> year+1, Jan-Mar -> year."""
    dates = pd.DatetimeIndex(dates)
    return pd.Index(dates.year + (dates.month >= 11).astype(int), name="winter")


def in_season(dates: pd.DatetimeIndex) -> "pd.Index | object":
    """Boolean mask for November-March dates."""
    m = pd.DatetimeIndex(dates).month
    return (m >= 11) | (m <= 3)


def triplet(station: dict, cfg: dict) -> str:
    return f"{station['id']}:{cfg['state']}:{cfg['network']}"


def station_table(cfg: dict) -> pd.DataFrame:
    df = pd.DataFrame(cfg["stations"])
    df["triplet"] = [triplet(s, cfg) for s in cfg["stations"]]
    df["start"] = pd.to_datetime(df["start"] + "-01")
    return df


def stations_active_for_winter(winter: int, cfg: dict) -> list[int]:
    """Station IDs that were reporting for the whole of a winter (started on/before 1 Nov)."""
    start, _ = winter_bounds(winter, cfg)
    st = station_table(cfg)
    return st.loc[st["start"] <= start, "id"].tolist()


def expected_station_counts(cfg: dict) -> pd.Series:
    return pd.Series(
        {w: len(stations_active_for_winter(w, cfg)) for w in winters(cfg)}, name="n_expected_stations"
    )
