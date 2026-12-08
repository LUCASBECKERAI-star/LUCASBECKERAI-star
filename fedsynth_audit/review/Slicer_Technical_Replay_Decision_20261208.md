# Technical execution decision after genuine 3D Slicer reference review

Decision date: 8 December 2026. Scope: the fixed 162-case historical supplied-mask replay and the separately fixed 18-case, ten-arm stress analysis. This is an execution decision under Lucas Becker's existing authorization to complete the scientific strengthening work. It is not journal submission approval or author sign-off.

## Decision

Proceed with a single consistent, source-frozen historical headless implementation for all 162 primary cases. Preserve original public MRI/CT/mask bytes, all three actual float32 model outputs, model-space inputs, manifests, versions, failures and tables. After a successful complete primary aggregate, run all fixed regional QA comparisons and the separate fixed Stress18 study. Both release gates must bind this exact document and their respective reviewed source snapshots.

The reason is the completed direct comparison with the actual Slicer application: five genuine cases cover the three centers and both additional area-resize transformation classes. All four mask stages, exact zero support and exact-one slice activation agree in all cases. An independent Slicer repeat of A001 is bit-identical across all 15 recorded stages. The numerical implementation differences listed below are observed, fully retained, small on the HU scale and insufficient to explain the much larger historical CT reconstruction errors. They support using one implementation consistently for the audit. They do not demonstrate clinical accuracy.

## Observed comparisons, not retrospective acceptance thresholds

The frozen combined evidence JSON has SHA256 `91b480ddc87d4f621da18eeeafea7a761d32f24da2fc604caf5047abcd26de66`. Its source reports, array comparisons and underlying provenance receipts are preserved separately. The following numbers compare the Slicer and headless median outputs inside the identical original nonzero supplied mask; they are not errors against CT.

| Case | Mean absolute difference (HU) | P99 (HU) | Maximum (HU) |
|---|---:|---:|---:|
| 1BA001 | 0.00364553 | 0.03033447 | 0.17007446 |
| 1BB002 | 0.00067642 | 0.00607300 | 0.04614258 |
| 1BC001 | 0.00137126 | 0.01177979 | 0.07113647 |
| 1BB152 | 0.00094484 | 0.00837708 | 0.07067871 |
| 1BC022 | 0.00319588 | 0.02664185 | 0.22427368 |

The first observed numerical difference is N4 in every case. The headless pilot used Python 3.12.16 and SimpleITK 2.4, while Slicer 5.10.0 used its own recorded runtime and actual N4 CLI. The planned primary replay uses the historical Python 3.11 major/minor environment with pinned research packages and records its actual patch/package versions. The pilot comparisons are not relabeled as tests of that future runtime. Full-cohort historical metric reproduction and all unexpected numerical differences remain subject to subsequent review.

No numerical Slicer equivalence threshold was prespecified. None is created retrospectively here. The underlying comparison reports retain their descriptive/no-declared-tolerance status. This decision authorizes producing the complete audit dataset; it does not turn the comparison into a formal equivalence study.

## Fixed analysis and failure handling

The primary manifest remains SHA256 `f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437`, exactly 162 IDs and 54 from each center. No pilot or sensitivity case is added. In particular, 1BC001 is an additional technical case. The released synthesis checkpoint remains SHA256 `52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda`; this work does not retrain it or claim authorship of its original training.

The regional QA stage uses all fixed feature sets, both targets, center-held-out fits and all declared comparisons. The full primary run, commit, file hashes and exact identities must be verified before fitting. New disjoint CT intensity strata and common-ROI bone Dice remain distinct from historical overlapping strata and historical whole-cube Dice. A successful fit does not imply improved synthetic CT reconstruction or independent external validation.

Stress18 remains a distinct fixed sensitivity study with twelve primary-overlap cases and six additional cases, ten conditions and nineteen predefined paired contrasts per case. It can start only after the actual complete primary aggregate is present and hash-bound. The technical baseline reproduction policy was explicitly declared after the known three-case pilot and before this future 18-case run: each plane and median must have mean absolute difference at most 0.01 HU and maximum at most 1 HU in the unchanged original ROI, with exact inputs, ROI, slice activation and output-background rules. These are engineering limits, not clinical acceptance thresholds or a retrospective Slicer test. Failure retains outputs and blocks a complete scientific release; it never triggers automatic threshold changes or case exclusion.

All original acquisition, inference, preservation and aggregation failures must remain visible. Incomplete results cannot be reported as 162 completed cases or 18 completed stress cases. Archived technical outputs alone do not authorize manuscript claims before the final consistency review.

## Scope boundaries and separate next experiment

This decision applies only to the original branch with an explicitly supplied SynthRAD mask. It does not validate the automatic MRI mask branch, native-space inverse geometry, anatomical registration accuracy, clinical MRI-only use, dosimetry, lesion detection or diagnostic equivalence with CT. Public input data are already registered/preprocessed. Synthesis-model training overlap remains unresolved and must be stated even when the QA regression is evaluated across centers.

The separately documented MRI-automask pilot (Amendment 04) must use the actual original Slicer BRAINSROIAuto route, preserve the native mask and compare against the original fixed CT/ROI with a background-only control. Its results cannot be silently substituted into the frozen historical cohort or used to shrink the primary evaluation ROI.

## Evidence available for review

The accompanying `Technical_Reference_Comparison_20261208.json`, CSV and Markdown record all twenty plane/median comparisons, every mask stage, active-slice counts, the A1/A2 repeat, underlying source paths and SHA256 hashes. Six complete Slicer archive receipts and five complete headless traces were inspected. The three historical saved-output comparisons, compact preprocessing checks, identity guards and targeted software tests are separately retained in the audit package. This execution decision does not certify unresolved raw reviewer correspondence or missing historical raw-data provenance.
