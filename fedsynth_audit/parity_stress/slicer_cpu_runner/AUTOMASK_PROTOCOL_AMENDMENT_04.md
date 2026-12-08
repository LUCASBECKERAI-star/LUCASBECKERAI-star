# Amendment 04 — explicit exploratory MRI-derived mask comparison

**8 December 2026, before running the upstream automatic-mask inference branch.** Historical supplied-mask results, their regional errors and the three-case controlled stress pilot are already known. This amendment specifies the next technical experiment; it does not confer prospective or independent-validation status on the study.

## Concrete question

The released Slicer implementation can accept a user-supplied mask or invoke BRAINSROIAuto on the input MRI when no mask is supplied. Our direct Slicer/headless comparisons so far cover only the explicit, supplied SynthRAD-mask branch. Agreement of those implementations does not establish that the supplied, expanded evaluation mask is the appropriate input mask for the model. The observed large contribution of low-CT-intensity voxels makes this a specific methodological question to test.

Use the reviewed original `FedSynthBrainBaseModel.preprocess` branch at upstream commit `6dbc764e38ee71756b408cc9257ff6e26bfdc449`, without changing its numerical code. It invokes BRAINSROIAuto with the MRI as input, output ROI mask, `fillValue=0` and `numberOfThreads=4`, followed by its existing N4 and synthesis operations. Record this actual thread setting separately from the requested two-thread inference environment. Preserve the generated mask before any model-grid conversion and the actual transformed mask used for inference.

## Cases and comparisons fixed before automatic-mask outputs

Use A001 as the first technical end-to-end check, then the existing five technical cases A001, B002, C001, B152 and C022 if the implementation completes and provenance is intact. These cases are the existing center/transform checks; they were not selected using automatic-mask performance. C001 remains outside the frozen primary 162. Five cases do not establish population performance.

Compare three explicitly labeled variants:

1. **Supplied-mask baseline:** the existing genuine headless/slicer outputs from the original supplied-mask path.
2. **Original MRI-automask path:** real inference through the original extension with `inputMask=None`, including its automatically generated mask and N4 step.
3. **Background-only mechanistic control:** retain the supplied-mask baseline predictions inside the MRI-derived model-space mask and set values outside that mask to the implementation's existing −1024 HU background. Do not re-infer this arm. It measures the consequence of a deterministic mask-based output rule and is not a newly learned CT reconstruction.

The third variant is derived only after the automatic mask exists and uses no reference-CT information to construct that mask or rule. Its results must be reported alongside the true automatic-mask inference, regardless of which variant appears better.

## Keep the reference and evaluation support unchanged

The original reference CT and the original supplied SynthRAD nonzero evaluation mask define the common primary comparison support for all three variants. Both remain byte/hash bound to their verified source. Do not restrict the primary CT error calculation to the new automatic input mask. Evaluate predicted −1024-HU background inside the original support as an ordinary prediction, including any wrongly excluded bone or tissue.

Record the fraction of the original evaluation ROI excluded by the MRI mask, CT-defined bone and soft-tissue fractions excluded, mask intersections and each full-input/output geometry. The CT-derived quantities are evaluation labels only. They must not tune the mask, its parameters or which variant is reported.

## Outcomes and limits

Report per-case global MAE and signed bias, combined bone ≥200-HU MAE, all four disjoint CT-intensity strata, equal-ROI bone Dice, and the original global and fixed regional disagreement features. Show native MRI/mask overlays for anatomic review without editing the data. Use descriptive paired differences for the five technical cases; no significance test, patient-level diagnostic conclusion or independent test claim.

If the difference is mainly explained by the background-only control, describe it as a masking/output-support effect. Do not call it improved learned anatomy. If automatic masking excludes bone or tissue and worsens those endpoints, retain that failure in the report. Selection of any future full-cohort deployment path requires a documented decision; the original supplied-mask evidence and fixed primary case list remain available.

This experiment does not yet test unregistered scanner data: the source MRI/CT pairs were already preprocessed by the public dataset. MRI-derived input masking alone therefore does not establish an end-to-end clinical MRI-only workflow or diagnostic CT equivalence.
