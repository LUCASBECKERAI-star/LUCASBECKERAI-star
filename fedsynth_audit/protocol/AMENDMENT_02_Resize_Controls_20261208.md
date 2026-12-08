# Amendment 02 — technical transform coverage

Recorded on 8 December 2026 before new inference on the additional controls.

## Reason and selection

The original technical controls 1BA001, 1BB002 and 1BC001 have identical crop and resized shapes. Case 1BC001 exercises cropping but not actual area downsampling. These controls therefore do not cover every transform used in the frozen 162-case analysis.

The archived case summaries identify seven cases with actual downsampling: 1BB152 (z dimension), and 1BC022, 1BC054, 1BC063, 1BC073, 1BC081, 1BC086 (x dimension). Add **1BB152** and **1BC022** as technical controls, one per affected dimension. Within the x-resize group, choose the lexicographically first ID. Selection is based on transform coverage, not synthesis accuracy or visual attractiveness.

Both added controls already belong to the frozen primary cohort. Do not change its 162 IDs or its historical inclusion/exclusion accounting. The original C001 technical control remains outside the primary cohort.

## Execution and interpretation

Recover the original MRI, CT and supplied mask with archive-member CRC verification and record their SHA256 values. Run the same instrumented headless code and the real Slicer application on identical inputs. Compare intermediate crop, resize, padding and normalization arrays; mask values and exact-one slice activation; individual predictions; and final median predictions. Retain all differences and source versions.

Agreement on these controls supports only the measured implementations, transform classes, data and settings. It is not a guarantee of parity for every unseen image or a clinical equivalence criterion. Do not select acceptance tolerances after inspecting the observed discrepancies.

## Status of this plan

This is a dated amendment to a retrospective, post hoc execution plan. The historical cohort results and transform summaries have already been inspected. This is **not preregistration** and the two controls are **not an independent validation cohort**.

## Separate preprocessing question

The current controlled stress experiments isolate filtering and additional zeroing after the archived preprocessing. They do not reconstruct the training paper's native-space body masking before preprocessing. A separate input-mask experiment must distinguish the mask supplied to N4/inference from a common evaluation support, and must not remove difficult voxels from the evaluation support to claim better synthesis.
