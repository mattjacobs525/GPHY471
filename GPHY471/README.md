# Gallatin storm types

**Which storm types build the Gallatin snowpack, and are they changing?**
Cluster ERA5 circulation into storm types, link them to SNOTEL snow-gain days across
southwest Montana (winters 1990-91 to 2025-26), train a classifier to predict snow-gain
days, and test trends in storm frequency and snow accumulation (Mann-Kendall + Theil-Sen).
Case study: winter 2025-26.

## Status

All steps have been run on real data (10 SNOTEL stations, 36 winters 1990-91 to 2025-26, ERA5 1990-2026, Daymet 1990-2025).
The tables and figures of the final run are in [`results/`](results/) (a snapshot; rerunning the scripts regenerates them in `data/processed/` and `reports/`).

| Step | Script | State |
|---|---|---|
| Access test | `00_access_test.py` | Run; periodRef=END confirmed |
| SNOTEL download, QC, snow-gain days | `01`, `02` | Run on real data |
| ERA5 download | `03_download_era5.py` | Run: 14 GRIB requests, resumable and restart-safe (re-attaches to Copernicus jobs already queued) |
| ERA5 composites and anomalies | `04_build_era5_features.py` | Run: 5,445 days, 36 winters |
| PCA, k-means storm types, composite maps | `05_storm_types.py` | Run: 12 PCs (67.9% of variance), k = 3 |
| Storm types vs snow | `06_link_storm_types.py` | Run |
| Logistic regression vs random forest | `07_predict_snow_gain.py` | Run |
| Trends + 2025-26 case study | `08_trends_case_study.py` | Run |
| Daymet cross-check (professor's comment) | `09_daymet_check.py` | Run |

## Quick start

```bash
conda env create -f environment.yml && conda activate gallatin-storm-types
# or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

pytest -q                                   # offline logic tests, no internet needed
```

### One-time ERA5 setup (free)
1. Create an account at https://cds.climate.copernicus.eu and log in.
2. Open the dataset page *ERA5 hourly data on pressure levels* and **accept the licence** (the API refuses otherwise).
3. Copy your API key from your profile page into `~/.cdsapirc`:
   ```
   url: https://cds.climate.copernicus.eu/api
   key: <your-personal-access-token>
   ```
   Never commit this file or paste the key into chat, notebooks or issues.

### GRIB reader on older Macs (macOS 12 or older, Apple-silicon or Intel)
Copernicus delivers GRIB files, read through `cfgrib` + `eccodes`. On macOS 13+ `pip install -r requirements.txt` is enough.
On older macOS pip cannot supply the ecCodes C library ("Cannot find the ecCodes library"). Fix: put it in a local folder
with micromamba (nothing else on your machine changes):
```bash
curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest | tar -xvj bin/micromamba   # Intel Mac: osx-64
./bin/micromamba create -y -p ./eccodes-env -c conda-forge eccodes
python scripts/03_download_era5.py --check-reader      # prints GRIB READER OK
```
The code finds `./eccodes-env` by itself. (`eccodes-env/` and `bin/` are git-ignored.) Downloading does not need the reader; only steps 04-08 do.

### Run order
```bash
python scripts/00_access_test.py            # step 1: proves SNOTEL + ERA5 access on winter 2025-26
python scripts/01_download_snotel.py        # step 2a: raw SNOTEL JSON + manifest
python scripts/02_build_snow_days.py        # step 2b: QC, noise, snow-gain days, threshold sensitivity
python scripts/03_download_era5.py          # step 2c: ERA5 via CDS (resumable; hours, start early)
python scripts/03_download_era5.py --status # how many requests are complete
python scripts/03_download_era5.py --jobs   # what is queued/running/finished on Copernicus and which planned request each is
python scripts/04_build_era5_features.py    # daily composites on SNOTEL days -> anomalies (uses whatever winters exist)
python scripts/05_storm_types.py            # PCA + k-means; LOOK at reports/fig_storm_type_composites.png
python scripts/06_link_storm_types.py       # which types make the snow
python scripts/07_predict_snow_gain.py      # logistic regression vs random forest (winter-held-out CV)
python scripts/08_trends_case_study.py      # Mann-Kendall + Theil-Sen, 2025-26 case study
python scripts/09_daymet_check.py           # Daymet (1 km) cross-check: agreement, trends, surface weather of each storm type
```
After looking at the composites, name the storm types in `config/study.yml` (`analysis.type_names`) and rerun 05-08.
`python tests/dry_run.py` runs 02 and 04-08 on synthetic data with planted storm types (about 1 minute) and checks they are recovered.
`00_access_test.py` writes `reports/access_test_2026.json`. **Read it before the full downloads**:
it reports the real AWDB response layout, whether the daily-value timing convention in
`config/study.yml` is confirmed against hourly data, and whether ERA5 shapes and values are sane.

## Layout
```
config/study.yml     every judgment call (stations, thresholds, domain, QC) in one place
src/gallatin/        snotel.py (AWDB client), snowdays.py (QC, noise, definition), era5.py, daymet.py (Daymet cross-check)
scripts/             numbered, run in order
tests/               offline tests, including an end-to-end test on synthetic data with known storms
docs/decisions.md    decision log and open questions: read this first
data/, reports/      generated; data/ is gitignored
results/             snapshot of the tables and figures of the final run (see results/README.md)
```

## What is and is not verified
* **Verified on synthetic data with known answers** (62 tests, plus `tests/dry_run.py`): day alignment, gap handling, denominators, sensor-step
  effects, unit conversion, ERA5 window mapping and request plan, job re-attach, recovery of planted storm types and trends.
* **Run on real data:** every step, 00 to 09 (see `results/`). Real results are checked by looking at the figures and tables, not by the tests.
* **Not independently validated:** the snow-gain definition (noise floor equals the 0.3-in primary threshold, sensitivity 0.2-0.6 in is reported), the choice
  of k, and the Daymet check (Daymet's inputs include SNOTEL).
