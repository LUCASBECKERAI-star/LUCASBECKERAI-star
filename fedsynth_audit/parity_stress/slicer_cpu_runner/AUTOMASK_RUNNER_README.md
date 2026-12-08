# Separate exploratory MRI-automask pilot

Status: prepared locally; no actual automatic-mask result is implied by these files. The approved scope is the exact copy in `AUTOMASK_PROTOCOL_AMENDMENT_04.md`. The successful supplied-mask parity pipeline and its outputs remain unchanged.

## Actual inference branch

The new `slicer_automask_export.py` calls the reviewed original extension with `inputMask=None` and `showAllFiles=True`. The four original extension source hashes and released checkpoint hash are checked. Actual BRAINSROIAuto and N4 CLI calls are delegated unchanged and their parameters/status/output are recorded before the original extension removes the CLI nodes. BRAINSROIAuto retains its original explicit `numberOfThreads=4` and `fillValue=0`; the inference environment and ORT retain two threads. This difference is intentional provenance, not a claim that every stage uses two threads.

The native generated mask is saved as `mask_generated_native.npy` before the original display branch can overwrite its node with the model-space array. Its observed native IJK-to-RAS matrix is recorded. MRI N4/crop/resize/pad/normalization, generated-mask crop/resize/pad, actual three-plane predictions, median and disagreement are recorded as lossless float32 arrays. Original unmasked plane containers and their median are also retained, explicitly including the original zero-initialized skipped slices. These raw containers are not validated predictions outside the inference mask.

The original SynthRAD mask is separately named `evaluation_mask` in source provenance and `evaluation_mask_native.npy` in the trace. It is never passed to automatic-mask inference. Native source headers for MRI, CT and evaluation mask and the actual final display-node geometry are recorded. Original `CopyOrientation` is explicitly not accepted as a correct native-patient mapping after crop/resize/pad.

## Workflow

`fedsynth-slicer-automask-pilot.yml` is a separate single-A001 workflow with the same official checksum-pinned Slicer distribution and verified public source/checkpoint artifacts as the completed reference run. Only committing this workflow to its matching `.github/workflows/` path on the isolated branch would trigger it; no launch has been performed by preparing the local file. Its artifact name is distinct: `fedsynth-exploratory-slicer-automask-1BA001-20261208`.

The actual app entry and launcher are separate files. The launcher differs from the successful original only in selecting the separate automatic-mask entry script. The entry retains all actual-app/runtime/source checks and adds the BRAINSROIAuto availability check. A successful actual run has status `REAL_SLICER_AUTOMASK_EXPLORATORY_TRACE_COMPLETE`; the trace status is `complete_exploratory_automask_trace_no_clinical_claim`. Neither is accepted by the supplied-mask parity comparator.

The first genuine pilot may still reveal an untested automatic-mask CLI/runtime problem. Partial outputs remain incomplete and are retained for diagnosis. No expansion is implicit in this A001 workflow. Timeout: 60 minutes for the job, 45 minutes for actual case execution. GPU is not required. Complete float32 arrays can produce several hundred MB of compressed artifacts; use the existing stream reader rather than large extraction.

## Fixed-reference evaluator

`evaluate_automask.py` uses the hash-verified completed headless reference only for the frozen reference CT model cube and original SynthRAD evaluation mask. Baseline predictions come from the complete genuine Slicer A1 archive. Actual automatic-mask predictions come from the new genuine archive. Source MRI/CT/evaluation-mask hashes, case identity, checkpoint, original source hashes, complete statuses, actual CLI sequence, transform shape and captured-plane/median consistency must pass.

All three prespecified variants are retained:

1. Supplied-mask baseline.
2. Genuine original automatic-mask inference, including its changed N4 and slice activation.
3. Background-only mechanistic control: unchanged baseline planes inside the nonzero automatic mask; original −1024 HU outside it. This arm performs no inference and uses no CT to construct the rule.

The same original evaluation support is used for every CT error, bias and bone-Dice calculation. Excluded bone or tissue remains in the error denominator. The evaluator reports original-mask exclusion fractions, all four disjoint CT groups plus combined bone ≥200 HU, global and regional disagreement, unchanged predefined QA feature definitions, and descriptive paired differences. It saves the derived control planes/median/range losslessly. It does not choose the most favorable arm or change the full-cohort deployment path.

Example after actual artifact acquisition and provider SHA verification:

```bash
research_runtime/bin/python strengthening_20261208/code/parity_stress/evaluate_automask.py \
  --reference-dir strengthening_20261208/results/headless_pilot/1BA001 \
  --baseline strengthening_20261208/results/slicer_reference/run_48045647681/slicer_A1_complete.zip \
  --baseline-sha256 42fd308fd1b62e9f2fbcc236d746c13226994cc6c9dad0fc275ea7f8b802519c \
  --automask "$FEDSYNTH_AUTOMASK_ARCHIVE" \
  --automask-sha256 "$FEDSYNTH_AUTOMASK_PROVIDER_SHA256" \
  --out strengthening_20261208/results/automask_A001_fixed_reference
```

The automatic-mask archive path and hash are intentionally unspecified until an actual artifact exists. The evaluator depends on the existing `audit_common.py`, `compare_stages.py`, `run_stress.py`, `slicer_cpu_runner/compare_archived_stages.py` and sibling `regionalqa/regional_qa.py`; the actual runner does not need the evaluator to export a case.

## Software verification and limits

Five tests use tiny artificial arrays solely to verify software properties: original ROI counts remain constant, excluded bone is penalized, fractional nonzero mask values are retained, CT cannot alter the deterministic control or CT-free feature outputs, all three arms are retained even if the automatic arm is worse, and nonfinite values are rejected even outside the evaluation ROI. These tests are not imaging study cases and do not test BRAINSROIAuto's actual output. The original source files, including the supplied-mask exporter, are not modified.
