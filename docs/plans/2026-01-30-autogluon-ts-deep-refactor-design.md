# AutoGluon TS Deep Refactor Design

Date: 2026-01-30

## Goal
Fix AutoGluon pipeline issues (timestamp frequency inference, Chronos quantile mismatch, AutoETS failures, PerQuantile/LinearStacker shape errors), rerun deep training (time_limit_multiplier=3.0), and regenerate today's reports.

## Architecture
Refactor `strategies/advanced_autogluon_predictor.py` into three explicit layers:
1) Data preparation: build long-form TS data using real daily timestamps from `Date`.
2) Quantile policy: select quantile levels per model family (Chronos vs others).
3) Ensemble gating: validate model compatibility and exclude known-failing ensembles.

## Data Flow
- Parse `Date` to pandas datetime and sort ascending.
- Build wide target matrix (80 series) and rolling covariates.
- Convert to long format using `timestamp` derived from `Date` (daily).
- Create `TimeSeriesDataFrame` with static features.

## Key Changes
- Replace integer `df.index` timestamp with datetime `Date` and enforce daily frequency.
- Introduce `_select_quantiles(model_family)`:
  - Chronos / Chronos-Bolt -> [0.1..0.9]
  - Others -> extended quantiles if supported
- Add `_validate_ensemble_config(train_data)` to disable AutoETS and skip PerQuantileTabular/LinearStacker when shapes are incompatible.
- Add structured logging for skipped models and reasons.

## Error Handling
- If `Date` parsing fails or gaps are detected, log a warning and fall back to a monotonic daily datetime index.
- Ensemble evaluation catches per-model exceptions and records them in `model_analysis.json` and in the report.

## Testing (TDD)
- Unit test: timestamps are datetime with daily frequency.
- Unit test: Chronos quantiles are 0.1..0.9.
- Unit test: ensemble validator excludes incompatible methods.

## Execution
1) Implement refactor with tests.
2) Rerun AutoGluon full pipeline with multiplier=3.0.
3) Regenerate tiered report and update daily report with resolved issues.
4) Commit and push outputs.

## Notes
- Planning files remain untracked unless requested.
- Reports for 2026-01-30 should reflect the new pipeline behavior.
