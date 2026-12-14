# Results of the final run (13 December 2026)

Snapshot of the tables (`tables/`) and figures (`figures/`) written by `scripts/00`-`09` on real data:
10 SNOTEL stations, winters 1990-91 to 2025-26 (Nov 1 - Mar 31), ERA5 pressure-level fields, Daymet V4 R1 single pixels.
Rerunning the scripts regenerates these files in `data/processed/` and `reports/` (they are not committed there).

Key files: `tables/storm_type_snow_table.csv` (storm types vs snow), `tables/trend_table.csv` (Mann-Kendall + Theil-Sen),
`tables/prediction_summary.csv` (logistic regression vs random forest), `tables/case_study_type_decomposition.csv` (2025-26),
`tables/storm_types.csv` (storm type of every day), `tables/daymet_*.csv` (Daymet cross-check).
Storm types: 1 warm SW flow, offshore trough; 2 offshore ridge, northerly flow; 3 cold interior trough (labels 0-2 in the CSVs).
The raw SNOTEL, ERA5 and Daymet downloads are not committed (ERA5 is licensed; all can be re-downloaded by the scripts).
