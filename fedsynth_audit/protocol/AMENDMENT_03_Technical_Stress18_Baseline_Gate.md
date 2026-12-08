# Amendment 03 — future Stress18 baseline reproducibility gate

**8 December 2026. Recorded after the three-case technical pilot and before execution of the full controlled 18-case stress analysis.** The previous pilot results and the first direct Slicer comparison are known. This is a prospective execution rule for a post-hoc study, not a preregistration or an independently derived clinical tolerance.

## Purpose

The 18-case analysis repeats inference on each unchanged saved baseline MRI before computing the prescribed perturbations. Differences caused by execution hardware or software must not be silently attributed to an input perturbation. Baseline MRI bytes, supplied mask, source case, model checkpoint and analysis support must remain bound to their verified originals.

## Fixed operational bounds for these future repetitions

For each of the three plane outputs and their median, compare repeated baseline outputs with the verified source outputs inside the identical nonzero evaluation mask:

- mean absolute voxel difference no greater than **0.01 HU**;
- maximum absolute voxel difference no greater than **1.0 HU**;
- shape, input identity, ROI membership and active slices exactly equal;
- exactly zero mask voxels must retain output background **−1024 HU**.

These are deliberately small engineering bounds for repeating the same deterministic synthesis calculation from the same model-space input. They are not validated limits for image quality, CT diagnostic equivalence or clinical acceptability. They are not applied retroactively to the separately descriptive Slicer comparisons. The three already completed local pilot repetitions were bit-identical, but this does not guarantee bit identity on another CPU host.

Any exceeded bound makes that case's baseline consistency gate fail. Preserve the observed arrays and the numerical discrepancies; do not enlarge the bounds automatically, discard the difficult case or release a reduced 18-case result as complete. A later change requires a separately dated justification and keeps the failed result visible.

## Unchanged analysis

The fixed list contains 18 case IDs: 12 primary-cohort members and six additional C cases. The primary cohort remains 162. All ten conditions, all 19 paired contrasts, both noise amplitudes and all fixed CT-defined evaluation strata remain included irrespective of effect direction. The finite-value and unchanged-denominator requirements remain in force.
