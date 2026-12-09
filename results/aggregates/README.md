# Aggregate results

Participant-free aggregates behind every number, table and figure in the manuscript. Each file holds
means, bootstrap intervals, sign-flip p-values, distributional summaries and counts. No file holds a
participant-level value or identifier. Family-unit counts are counts only, with no participant
labels or pedigree links.

Accuracy in the HCP files is the mean over the two test runs (MOVIE3, MOVIE4) of the mean over 18,954
fsaverage5 vertices of the Pearson correlation between predicted and measured responses on retained
movie rows. In the Spacetop files it is the same statistic averaged over the five test runs of
sessions 3 and 4. Spacetop results use the confound-regressed targets unless a key says
`unregressed`, and participants are the resampling unit because Spacetop releases no pedigree.

## Adaptation analyses (`adaptation/`)

| file | content |
|---|---|
| `personal_correction_confirmation.json` | ridge personalization minus the shared readout in the 30 confirmation participants: primary contrast, per-run contrasts, own minus another person |
| `personal_correction_fit.json` | fitting time and penalties of the shared readouts and personal corrections |
| `confirmation_selection.json` | counts of the participant selection rule |
| `shared_readout_gain.json` | shared readout minus zero-shot prediction, descriptive |
| `spatial_alignment.json` | spatial personalization against ridge personalization in the 30, with adjacent-vertex similarity and fitting time |
| `upstream_calibration.json` | the input-feature baseline in the 30 |
| `joint_finetuning.json` | joint fine-tuning against ridge personalization in the 30, with compute |
| `joint_finetuning_probe.json` | size and memory of the largest joint model, measured before training |
| `per_participant_finetuning.json` | the separate per-participant study of 30 other participants |
| `calibration_amounts.json`, `calibration_amounts_fit.json` | ridge personalization and the individual FIR model at 91, 356, 710 and 1,418 s, log-budget areas, penalty counts and fitting time |
| `lpft.json`, `lpft_selection.json`, `lpft_receipts.json` | ridge personalization + LP-FT at the four amounts, the final Holm family, selected steps and rates, step-0 agreement and GPU time |
| `spacetop_replication.json`, `spacetop_replication_fit.json`, `spacetop_replication_receipts.json` | the Spacetop replication in 79 participants: primary contrast, verdict, secondary contrasts, penalties, constant vertices and design counts |
| `ft_confirmation.json`, `ft_confirmation_selection.json`, `ft_confirmation_development.json` | the fine-tuning confirmation: HCP development of 12 recipes, Spacetop step selection and the scored contrasts against ridge personalization |
| `group_reference.json` | the intersubject correlation reference in both cohorts, descriptive |
| `cortical_maps.npz`, `cortical_maps_summary.json` | group-mean vertex maps (float32, 18,954 vertices) of the 30 HCP and 79 Spacetop participants and their scalar summaries |
| `hcp_full_cohort.json`, `hcp_full_cohort_fit.json`, `hcp_full_cohort_receipts.json`, `hcp_full_cohort_maps.npz` | the full HCP cohort (174 participants, 89 family units): family-equal and participant-equal estimates, cohort subsets, per-run results, the ISC reference, family-equal group maps, penalties and fold checks |
| `option_b_hcp.json`, `option_b_spacetop.json`, `option_b_fit.json`, `option_b_receipts.json` | full-cohort ridge personalization learning curves (91 to 1,418 s, and 2,907 s in Spacetop) and 1,418-s spatial personalization in both cohorts, with penalties, constant-vertex counts and fitting time |

## Participant specificity (top level)

| file | content |
|---|---|
| `symmetric_centring.json` | HCP specificity of the learned representation against the input features with both feature sets centered within clips (key path `comparison.corrected.specificity`) |
| `symmetric_bundle_receipt.json` | checks of the per-clip centered feature arrays |
| `spacetop_gates23_regressed.json` | Spacetop specificity on the confound-regressed targets |
| `individual_prediction.json` | the phase-randomization control |
| `mechanism_compactness.json`, `nuisance_residualized.json`, `nuisance_as_target.json` | rank-10 factor summaries and nuisance controls quoted as limits in the Supplementary Information |

## Differences from the development copies

The numbers in every file are those the manuscript was audited against. Twenty-nine files differ
from the development copies in metadata only, as listed below. No number changed. Four keys were
removed and five keys were renamed. The other nine files, seven JSON files and both cortical-map
files, are byte-identical to the development copies.

| files | change |
|---|---|
| 22 of the 27 files with an `analysis` field | free-text description rewritten without internal stage labels |
| `symmetric_centring.json`, `spacetop_gates23_regressed.json` | an absolute path and a host path replaced by a description |
| `symmetric_centring.json`, `symmetric_bundle_receipt.json`, `nuisance_as_target.json`, `nuisance_residualized.json`, `spacetop_replication.json`, `spacetop_gates23_regressed.json`, `ft_confirmation.json` | paths and names of unreleased files replaced by a description, or by the released path |
| `symmetric_centring.json` | internal entry point replaced by a description, platform string shortened to `macOS x86_64` |
| `symmetric_centring.json`, `group_reference.json`, `cortical_maps_summary.json` | keys holding commits of the private development repository removed |
| `per_participant_finetuning.json` | host name removed from the CPU description |
| `calibration_amounts.json`, `lpft.json`, `joint_finetuning.json`, `group_reference.json` | short stage labels and internal module names replaced by method names or removed |
| `joint_finetuning_probe.json` | key holding a cluster job number removed |
| `calibration_amounts_fit.json` | five timing and memory keys renamed from stage labels to method names (`fit-ridge_wall`, `fit-fir_wall`, `FIR_ridge_paths_setup`, `fit-ridge`, `fit-fir`) |

## Checks and code

`SHA256SUMS` pins every file. `tests/test_adaptation_aggregates.py` checks the pins and the
invariants that tie the analyses together.
