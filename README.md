# Self-supervised learning and foundation models for shipboard sensor data imputation: source code

Source code of the paper "Evaluating Self-Supervised Learning and Foundation Models for Shipboard
Sensor Data Imputation on LNG Carriers". The repository holds the experiment scripts, the model
code they import and the configuration values of the analysis protocol.

## Data availability

The vessel data are covered by a non-disclosure agreement and cannot be shared. This repository
contains no data in any form: no raw or derived measurements, no window arrays, no manifests, no
result files, no model weights and no logs. Fleets are called Alpha, Beta and Gamma (keys `alpha`,
`beta`, `gamma`) and vessels carry placeholder names (`Alpha-1`, ..., `Gamma-3`). To run the code
you need your own data arranged as described below.

## Layout

    explore/                    experiment and analysis scripts, protocol.yaml, protocol_addendum.yaml
    src/lngc_ssl/               model and schema code imported by the scripts
    configs/fleets.example.yaml fleets, vessels, evaluation periods and training months

`explore/common.py:protocol()` loads `protocol.yaml` and merges `protocol_addendum.yaml` over it.
Both files hold configuration values only (seeds, thresholds, hyper-parameters, run lists).

## Expected input

Most imputation scripts read a window directory:

- `<vessel>.npy`: evaluation windows, float32, shape windows x tags x 512, 1-min resolution,
  native units, missing values as NaN. Optional `<vessel>_train.npy` (training windows, same tags)
  and `<vessel>_snap.npy` (1-min snapshot version).
- `manifest.json`: `{"L": 512, "vessels": {"<vessel>": {"fleet": "beta" | "gamma",
  "channels": [tag names, one per row of the array], "window_ends": [timestamps], ...}}}`.

Tag names follow the ISO 19848 path style, for example `/Engine/MainEngine1/Shaft/Power`; several
scripts select key tags by such names. For exports with other tag names, extend the patterns in
`KEY_GROUPS` (`explore/impute_u3.py`, `explore/impute_u8.py`) and in the long-gap scripts. `explore/shipdata_windows.py` and `explore/fleet_windows.py`
build these directories from raw exports (one parquet file per vessel and month, or per vessel).
Vessel names are taken from `configs/fleets.yaml` (copy `configs/fleets.example.yaml`, or set
`FLEETS_CONFIG`), from the vessel lists in the two protocol files, and, for the representation
scripts, from `src/lngc_ssl/data/schema.py:VESSELS`. Replace the placeholders consistently.
The per-vessel random stream of `shipdata_windows.py` is seeded from the vessel name, so window
draws depend on the names used.

Outputs go to `results/` under the repository root, or to `EXPLORE_OUT`.

To exercise the pipeline without vessel data, `python -m explore.make_toy_input --out data/toy_windows`
writes random arrays in this layout. They are produced by a random number generator alone, are not
derived from the vessel data and are not representative of them. For example,
`python explore/ridge_k.py data/toy_windows toy_ridge.parquet` then runs the target and gap draws, the
companion rule and the within-window regressions on them.

## Environment

Python 3.13, PyTorch 2.16, chronos-forecasting 2.3.2, scikit-learn, statsmodels, pandas, numpy
(see `requirements.txt`). The SAITS, BRITS and CSDI scripts need PyPOTS 1.5 and the MOMENT scripts
need momentfm 0.1.4; these may require a separate environment. Run scripts from the repository
root, as `python -m explore.<name> ...` or `python explore/<name>.py ...` as given in each
docstring.

Chronos-2 weights are downloaded from Hugging Face (`amazon/chronos-2`) on first use. To use a
local copy, set `CHRONOS2_PATH` to its directory.

## Scripts

| Script | Analysis |
|---|---|
| `shipdata_windows.py` | Evaluation and training windows of fleets Beta and Gamma from the raw monthly export, as 1-min means and 1-min snapshots |
| `fleet_windows.py` | Evaluation, fresh and training window sets of fleets Alpha and Gamma, and windows from a 10-s raw export |
| `fuelcast_prep.py` | Window arrays from the public FuelCast data set |
| `real_gaps2.py` | Structure of real gaps on the full minute timeline, including the whole-logger check |
| `cadence.py`, `m8_cadence.py` | Sampling-cadence diagnostics; comparison of 1-min means and 1-min snapshots |
| `impute.py` | Gap imputation on the stage-1 data: forward fill, linear, cross-channel XGBoost, MOMENT zero-shot and domain-adapted |
| `impute_bench2.py`, `impute_bench4.py` | SAITS and BRITS baselines with robust and instance normalisation, PCHIP, local-level Kalman smoother |
| `impute_u3.py` | Fleet-trained SAITS transferred to an unseen vessel, leave-one-vessel-out, with fine-tuning and small-data controls |
| `impute_u8.py` | Redundancy-controlled evaluation (target and highly correlated companion tags hidden) with within-window regression baselines |
| `impute_u9.py`, `u9_verdict.py` | In-window self-validated method selection on fresh windows |
| `impute_u11.py` | Whole-logger outages with gap lengths drawn from the empirical distribution |
| `impute_u12.py` | Chronos-2 zero-shot, with covariates and with LoRA fine-tuning; MOMENT small and large |
| `impute_u14.py` | Chronos-2 architecture trained from random weights and full fine-tuning, against the pretrained model |
| `impute_u15.py`, `u15_verdict.py` | Key operational tags and fuel totals; FuelCast |
| `impute_m3.py` | Amount of contiguous target-vessel history an in-domain imputer needs |
| `impute_m7.py` | Context length of SAITS and MOMENT |
| `ridge_k.py` | Within-window ridge regression with 5, 10 or 20 covariate tags |
| `m5_reanalysis.py` | Non-overlapping windows, ratio of mean errors and two-stage cluster bootstrap intervals |
| `r08_verdict.py`, `timing_r08.py` | Seed repeats, tuned small scratch control, inference time per series |
| `r12_reanalysis.py` | Steady versus transient gaps, key tags in operating terms, expected error reduction under the real gap-length distribution |
| `r13_sensitivity.py` | Sensitivity to the companion threshold and context length; AR baseline under outages |
| `r14_context1024.py`, `csdi_feasibility.py` | 1024-min versus 512-min context; memory and time of one CSDI training epoch |
| `r15_long_gaps.py`, `r15_short_states.py` | Gaps of 24 h to one week by operating state; operating-state labels for the short-gap results |
| `r16_physics.py` | Ship-physics features in the within-window regression |
| `rv1_robustness.py`, `rv1_forward.py` | Nonlinear baselines on the same covariates, forward-only filling, partially or asynchronously missing covariates |
| `rv1_consistency.py` | Physical consistency of independently imputed shaft power, torque and speed |
| `rv1_budget.py`, `rv1_budget_verdict.py` | Training budget of the scratch controls; error by budget with intervals and figure |
| `rv1_resolution.py` | The same 12-h gaps imputed on 1-min and on 10-min means |
| `rv1_long_verdict.py` | Absolute errors of long gaps with bootstrap intervals, gap totals and the effect on a speed-power fit |
| `rv1_fleet_sensitivity.py`, `rv1_verdict.py` | Per-fleet and leave-one-fleet-out ratios; summary of the robustness experiments |
| `example_window.py`, `example_fig.py`, `paper_figs.py` | Example window, figures, tables and quoted numbers |
| `features.py`, `extract.py`, `longctx.py`, `tsfm.py`, `models.py`, `metrics.py` | Label-free representation experiments: frozen-encoder embeddings, long-context patch encoder, foundation-model embeddings, probes and metrics |
| `common.py` | Paths, protocol access, hashing and run bookkeeping |

The representation scripts (`features.py`, `extract.py`, `longctx.py`, `tsfm.py`, `impute.py`) read
fold files (`results/folds/<fold>/`) and encoder checkpoints produced by data-preparation and
pretraining steps that are not part of this release.

## Licence

MIT, see `LICENSE`.
