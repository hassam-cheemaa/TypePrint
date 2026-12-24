# Audit of the original and revised offline experiments

This document covers the historical 200-attempt experiment for one enrolled benchmark user. For the separate 2,340-attempt evaluation of the current live scorer, see the [main README](../README.md#benchmark-results).

## Findings and changes

| Finding | Action and verification |
|---|---|
| Original hybrid accepted only two genuine attempts. Its fixed boundary of 2/3 produced 0% FAR and 98% FRR. | Selected the revised threshold on validation accuracy, breaking ties by lower FAR. The follow-up test showed 5% FAR and 45% FRR. |
| Original MLP had 49% FRR on the test split. | Evaluated 36 configurations covering architecture, features, regularization and seed. Selected on validation accuracy with FAR as a tie-breaker. The chosen raw-feature MLP uses hidden layers 32 and 16 and lowered test FRR to 39%. |
| Revised FIS validation-selected parameters did not transfer as well as the original FIS. | Preserved both runs. The revised FIS scored 66.0% test accuracy compared with 73.5% originally. Both runs are preserved as offline results. |
| The original evaluation notebooks did not provide an executable browser interface or launch instructions. | An earlier browser build exposed this offline comparison. The current app focuses on live enrollment and verification. |
| The original README and ignore file were empty. | Added run instructions, experiment entry points, and exclusions for environment and generated caches. |

## Measured comparison on the same 200 attempts

| Model | Original accuracy | Revised validation accuracy | Revised test accuracy | Revised test FAR | Revised test FRR |
|---|---:|---:|---:|---:|---:|
| MLP | 72.0% | 93.5% | 78.0% | 5.0% | 39.0% |
| Mamdani FIS | 73.5% | 83.0% | 66.0% | 13.0% | 55.0% |
| Hybrid | 51.0% | 94.5% | 75.0% | 5.0% | 45.0% |

The best revised validation candidate was selected without fitting thresholds or model parameters to the test rows. The test split was already reported for the original experiment. Treat the figures above as a follow-up comparison on an existing split. The enrolled user is s002, the positive class contains 100 test attempts, and the negative class contains 100 attempts from distinct held-out impostor identities. This experiment cannot establish a population-level accuracy or optimality guarantee.

## Verification and remaining limits

- Checked 20,400 source rows, field lineage, class labels, attempt identities, split counts, disjoint impostor identities and separate genuine sessions.
- Inspected all four notebooks, compiled their 43 nonempty code cells, and checked that all saved cell outputs were error-free. Original PyTorch import fails in the restricted execution session, so the original notebooks that require it were not rerun end to end. The audit independently reads the original local tensor checkpoint and replays its MLP forward pass using NumPy.
- Independently reproduced validation scores, original test scores and decisions, confusion counts, rates, and original noise FAR/FRR at 0, 5, 10 and 20 ms.
- Verified all 200 revised offline scorer decisions and scores against the revised batch export.
- Original runtime measurements were reviewed as saved outputs. The revised runtime was not compared with those values because the implementation differs.
- AI assistance contributed to this follow-up training, audit code and frontend. Review permissible use with the instructor and disclose the assistance if presenting or submitting this version.
