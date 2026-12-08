# Regional technical QA: fixed exploratory analysis

This module evaluates genuine, previously computed MRI-to-sCT outputs and predicts their **case-level technical error**. It does not generate or improve an sCT volume. The supplied software tests use tiny artificial arrays solely to verify code; their temporary outputs are not patient results and are not retained as study evidence.

## Inputs and sequence

Use only after the synthesis/reference geometry, HU interpretation and mask handling have been checked. The extractor does not establish those properties by itself.

1. Prepare one common-grid NPZ per actual case, containing `mr`, `ct`, `mask`, `plane0`, `plane1` and `plane2`. Each array must have the same three-dimensional model-grid shape. Predictions and MRI must be finite throughout; reference CT must be finite inside the evaluation support. Masks must be finite in `[0,1]`; all nonzero mask voxels form the support, including fractional edges.
2. Freeze `cases.csv` with `case_id,center,npz_path`. Relative NPZ paths resolve against the manifest directory. Every case ID must be unique; two IDs cannot point to the same NPZ. Include all intended cases, including difficult cases and processing failures. Do not select cases based on measured error or score behavior.
3. Extract metrics/features into a new output directory:

```bash
python regional_qa.py --manifest cases.csv --out regional_outputs
```

4. Fit/evaluate the fixed QA regressions:

```bash
python train_regional_qa.py \
  --features regional_outputs/regional_features_targets.csv \
  --cases cases.csv \
  --primary-manifest /path/to/protocol/primary_162_frozen.csv \
  --out loco_outputs
```

The trainer binds each real fitting run to the original 162-case manifest with SHA256 `f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437`. It requires exactly 54 cases in each center A/B/C and the exact original ID/center mapping, then verifies an exact one-to-one feature-table match. Matching an arbitrary shortened or substituted case list is insufficient. Missing/extra cases, duplicate IDs and center changes are rejected. Additional columns in `cases.csv`, such as paths, are not model inputs. The feature table itself has a strict whitelist. Output directories must not already exist. Software tests use a separate programmatic fixture-only entry point that refuses real case IDs and writes `COMPLETE_SOFTWARE_TEST_ONLY`; it is unavailable in the command-line interface.

## Evaluation labels and disjoint CT strata

Reference CT is used to calculate evaluation labels and strata. The four mutually exclusive intensity classes are:

- CT `< -200 HU`;
- CT `>= -200 and < 200 HU`;
- CT `>= 200 and < 500 HU`;
- CT `>= 500 HU`.

Thus a voxel at exactly 200 HU appears only in the bone classes, and a voxel at exactly 500 HU appears only in the highest class. The extractor checks that the four classes cover every supported voxel exactly once and that their voxel-weighted absolute-error contributions reproduce the global MAE. These are **intensity classes, not anatomical segmentations**. In particular, the lowest class is not assumed to be extracranial air.

The separate bone target includes CT `>=200 HU`. The interface proxy is a two-model-voxel morphology band, restricted to the support. It is not a physical-millimeter boundary or a validated bone–air anatomical interface. Regional correlations are calculated separately within each case; the available output does not turn sampled voxels into independent patient observations.

## CT-free runtime features and mask qualification

`runtime_features(planes, mask)` has no reference-CT argument. It uses the median-fused prediction and the three plane predictions. The supplied mask still needs provenance: a dataset-provided mask is not automatically an MRI-derived runtime mask. Calling the scalar features CT-free does not certify an MRI-only deployable pipeline.

The four model groups are fixed in `regional_qa.FEATURE_GROUPS`:

| Group | Input |
|---|---|
| `constant_train_median` | No image features; median observed target in training centers |
| `mean_range_alone` | Mean cross-plane range |
| `global3` | Mean range, 95th-percentile range, mean median absolute deviation |
| `regional12` | Global three; predicted bone fraction; predicted bone mean/P95 range and mean MAD; predicted soft/low-intensity mean range; predicted interface mean range; bone/interface absence flags |

The regions used for features are defined by the **predicted** median sCT, never by reference CT. The feature names are fixed rather than selected automatically from numeric columns. CT-derived target values and CT-defined group fractions cannot enter the model via the input whitelist. This protects the supplied implementation; manually relabeling CT-derived values as a permitted feature would still violate provenance and is not certified by a column-name check.

## Targets and interpretation

The primary target is observed bone MAE (`bone_mae_hu`); the secondary target is observed global MAE (`full_mae_hu`). Both are per-case values calculated against reference CT. If a target is missing or nonfinite, the trainer fails explicitly; it does not silently remove that case. A case with no CT bone has an undefined bone MAE and requires explicit handling in the study protocol before this fixed joint analysis can proceed.

The reported **prediction MAE** is the mean absolute difference between predicted case-level reconstruction MAE and observed case-level reconstruction MAE. It is an error of the QA estimator. A smaller value does not mean that the underlying generated CT has become more accurate; the image outputs are unchanged.

## Leakage control and fixed preprocessing

Each center is held out once. Every model is fitted only on the remaining centers. For nonconstant models the sequence is:

1. Replace structural missing regional features with their median from training cases only.
2. If a feature is missing in every training case, use a fixed zero fill and record this condition in `fold_models.json`; retain the column.
3. Apply `log1p` to the nonnegative features.
4. Fit `StandardScaler` using training features only.
5. Fit `Ridge(alpha=1.0)` with its usual intercept, without a hyperparameter search.

Structural NaN is allowed only for a region's summary when that predicted region is absent. Bone/interface NaNs must agree with their explicit absence flags. Infinite values, negative range features, missing global features or nonfinite target values are rejected. There is no imputation of CT target labels.

All models use the same fixed nonnegative prediction rule `max(0, raw_prediction)`. This is a declared outcome-domain restriction, not a rule selected after inspecting performance. Raw predictions and clipping counts are retained for audit.

The computational minimum is one finite training case, because a constant prediction and the fixed regression are mathematically computable then. **This is not a sample-size, power, adequacy or clinical-validation claim.** Model records flag training sample counts that do not exceed the number of input features. A cohort with only one center yields explicit failed LOCO folds because no training cases remain.

## Comparisons and uncertainty

Both targets receive all six fixed pairwise comparisons: each nonconstant group against the constant; global three against mean range; regional twelve against mean range; regional twelve against global three. Results are reported pooled and for every held-out center, regardless of direction.

The paired difference is:

`absolute QA-prediction error of model - absolute QA-prediction error of reference`.

Negative differences favor the named model. Confidence limits are descriptive percentile intervals from **5,000 paired patient bootstrap resamples within each observed center**, preserving the observed center counts. They condition on the already fitted LOCO models; the models are not retrained inside bootstrap. These intervals omit variability from retraining, overlapping training sets between folds, model-selection decisions and sampling new centers. They are exploratory summaries, not confirmatory evidence of transportability. There is no multiplicity correction, no selected winning model, no AUROC and no threshold optimization.

All work on the known 162-case cohort is **post hoc**. Fixing this code now does not make earlier analyses prospective, and LOCO separation of the QA regressor does not establish independence from the released synthesis checkpoint's training cohort. Any independent validation cohort must be separately documented and remain unexamined during model development.

## Outputs

The extractor writes `regional_metrics.csv`, `regional_features_targets.csv` and input-hash provenance. It fails on invalid case arrays rather than treating them as successful observations.

The trainer writes:

- `loco_predictions.csv`: every case, target and model, with observed label, raw/clipped prediction, absolute QA-prediction error and failure status;
- `fold_status.csv`: every expected fold, its sample counts and any failure;
- `model_summary.csv`: pooled and center-specific summaries, suppressed if any required predictions are missing;
- `paired_comparisons.csv`: all fixed comparisons and conditional descriptive intervals;
- `fold_models.json`: training case IDs, train-only preprocessing, coefficients, clipping rule and all-missing-feature diagnostics;
- `provenance.json`: exact input/code hashes, software versions, model definitions and scope limitations.

If an input validation error occurs, `provenance.json` records `FAILED_NO_VALID_ANALYSIS`. Failed model folds remain visible as failed case predictions. Incomplete pooled results are not silently calculated from the remaining successful folds. The CLI exits nonzero for invalid inputs or failed folds.

## Software tests

```bash
python -m unittest -v test_regional_qa
```

The tests cover reference-CT feature leakage, held-out-label leakage, held-out-feature leakage into preprocessing/training, disjoint HU boundaries, invalid/nonfinite inputs, case omissions and duplicates, structural missingness, fixed clipping, complete fold accounting and stratified paired resampling. Tiny artificial arrays are confined to these software tests; they are not converted patient MRI data and cannot be used in the paper as evidence of performance.
