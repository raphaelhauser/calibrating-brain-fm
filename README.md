# Calibrating a brain foundation model to individual viewers

Code and aggregate results for "Calibrating a brain foundation model to individual
viewers" by Raphael Hauser, Emre Kavak, Young-Eun Lee and Manish Saggar. The paper asks how far a
frozen brain encoder, TRIBE v2, can be calibrated to one viewer's cortical responses to movies. It
compares ridge personalization, spatial personalization, fine-tuning and individual encoding models
in HCP 7T and Spacetop.

Every number in the manuscript can be checked from the participant-free aggregates in this
repository, without access to the imaging data. Running the methods themselves needs the HCP and
Spacetop data and the TRIBE v2 checkpoint, which are not redistributed.

## Code layout

- `results/aggregates/`: the aggregates behind every number, table and figure. Its `README.md`
  describes each file and lists how the files differ from the development copies.
- `analysis/`: scripts that regenerate every figure and table from the aggregates.
- `methods/`: reference implementations of the methods.
- `tests/`: checks of the aggregates and of the release.
- `NOTICE.md`: license scope and the terms of the external data.

## Reproducing figures and tables

Python 3.11 or later with NumPy, SciPy, scikit-learn, Matplotlib and pytest is enough. From the repository root:

```bash
pip install -e ".[test]"
make test       # python3 -m pytest -q
make figures    # Figs. 1, 2, 3 and 5 and two supplementary figures into output/figures
make tables     # the 13 generated LaTeX tables into output/tables
make maps       # Fig. 4 and two supplementary map figures (needs nilearn: pip install -e ".[maps]")
```

The test suite verifies the SHA-256 checksums and cross-analysis invariants of the aggregates,
compiles every Python module, scans for private paths or identifiers and tests the spatial method on
synthetic data. Generated figures (PDF and PNG) and LaTeX tables are written to `output/`.

## Method code

The modules in `methods/` hold the computations that produced the aggregates, separated from the
scripts that loaded participant data on an authorized host. They are importable library code with no
private paths. The method functions take the data directory as an argument or read it from the
`CBFM_DATA` environment variable. `methods/common.py` describes the expected layout.

| module | methods |
|---|---|
| `common.py` | data layout, family-aware folds and donors, nested calibration amounts, per-vertex Pearson accuracy, the ridge solver, 10,000-draw bootstrap and sign-flip statistics (participant, family-equal and participant-equal), Holm adjustment, log-budget area |
| `ridge_personalization.py` | shared readout, ridge personalization with leave-one-run-out (HCP) or leave-one-session-out (Spacetop) penalty selection, calibration amounts, comparisons with another person |
| `spatial_personalization.py` | 20-mm geodesic searchlights on fsaverage5, searchlight orthogonal Procrustes with constant-vertex masking and identity fallback, the transposed mapping, adjacent-vertex similarity |
| `joint_finetuning.py` | the reconstruction of TRIBE v2's own fine-tuning with its rank-128 readout |
| `lpft_and_lora.py` | ridge personalization folded into an affine readout, LP-FT, LoRA adapters and the nested step selection |
| `fir_and_inputs.py` | the input-feature baseline and the individual FIR model at delays of 3 to 7 s |
| `parcel_specificity.py` | prediction of individual-specific responses in Schaefer-1000 parcels, own minus other, phase-randomization control |
| `isc_reference.py` | the intersubject correlation reference and the cortical group maps |

Running the methods end to end needs data that are not redistributed. These are the HCP Young Adult
7T movie runs with the restricted pedigree for family units, Spacetop (`ds005256` and `ds007070` on
OpenNeuro) and the `facebook/tribev2` checkpoint with its feature extractors. Fine-tuning also needs
PyTorch and a GPU. Imaging preprocessing and feature extraction are described in the Methods and are
not part of this release. The pure helpers, including the spatial method, are tested on synthetic
data in `tests/test_public_release.py`.

The 20-mm searchlights of the spatial method were read from a precomputed index.
`spatial_personalization.build_searchlights` rebuilds them from the fsaverage5 surfaces and
reproduces the recorded searchlight sizes exactly (43 to 296 valid vertices, median 155). It has not
been compared with the original index vertex by vertex.

In `parcel_specificity.py`, the released values come from fsLR grayordinates averaged within the
dense Schaefer-1000 parcels. The functions also accept parcel means from fsaverage5, but those
will not reproduce the released numbers. The code of the phase-randomization control was not
recovered. Its function follows the description in the Supplementary Information and is not
expected to reproduce the released value exactly.
