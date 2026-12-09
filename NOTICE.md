# Licensing and data notice

The MIT License in `LICENSE` covers the software in this repository: `analysis/`, `methods/`,
`tests/`, the `Makefile` and `pyproject.toml`. `CITATION.cff` describes that software. Authorship of
the manuscript is given in the paper itself.

The aggregate results in `results/` are licensed under the Creative Commons Attribution 4.0
International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/), as stated in
`results/LICENSE`.

No participant-level data are redistributed. This repository holds no imaging data, time series,
predictions, stimulus files or participant identifiers, and no pedigree information beyond
summary counts. The files in `results/aggregates/` report only means, intervals, p-values,
distributional summaries and counts. Counts of family units are given without participant
identifiers or links between participants.

The analyses used these external resources, which are not redistributed and remain under their
own terms:

- Human Connectome Project Young Adult S1200 release (WU-Minn HCP Consortium), available through
  ConnectomeDB under the HCP Open Access Data Use Terms. The family structure comes from the HCP
  Restricted Data, which require a separate Restricted Data Use agreement.
- Spacetop, available from OpenNeuro as `ds005256` (raw data) and `ds007070` (fMRIPrep
  derivatives) under CC0.
- TRIBE v2 and its `facebook/tribev2` checkpoint, under the Creative Commons
  Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0) set by its authors. The method
  code imports the TRIBE v2 package, and this repository holds none of its code or weights.
