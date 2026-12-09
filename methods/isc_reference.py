"""Intersubject correlation reference and the arithmetic of the cortical maps.

This module implements the Methods sections on the intersubject correlation reference and on
the cortical maps. The reference for a participant is the mean measured test-run response of the
people whose mean calibration response formed that participant's shared readout. In HCP these
are all cohort participants outside the participant's family-held fold, so no relative enters. In
Spacetop they are the participants outside the fold. The reference is scored with the same
accuracy metric as every method, so its accuracy is the intersubject correlation of the test
movies. It is a measured reference, not a method, because it needs other people's responses to
the test movies. The cortical maps keep the per-vertex correlations behind each accuracy and
average them over test runs, then over participants (family-equal in full-cohort HCP).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from methods.common import accuracy_runs, vertex_pearson
from methods.ridge_personalization import GroupResponse


# ----------------------------------------------------------------------------- the reference

def fold_references(test_responses: Mapping[str, np.ndarray], folds: Mapping[str, int]) -> dict[int, np.ndarray]:
    """The reference of every fold: the mean test response of all participants outside it.

    ``test_responses``: each cohort participant's stacked test-run response, (M, V) (HCP: MOVIE3
    then MOVIE4, 1,395 rows, Spacetop: the five test runs, 1,820 rows). ``folds``: each
    participant's outer fold. The fold-excluded mean is (sum over everyone minus sum over the
    fold) / (n minus n_fold), so it averages 139 to 141 people in HCP and 63 or 64 in Spacetop.
    For many participants, feed a ``GroupResponse`` one response at a time instead.
    """
    groups = GroupResponse()
    for p, y in test_responses.items():
        groups.add(folds[p], y)
    return {k: groups.outside(k) for k in sorted(set(folds.values()))}


def reference_accuracy(reference: Mapping[str, np.ndarray], target: Mapping[str, np.ndarray],
                       runs: Sequence[str]) -> dict[str, float]:
    """Accuracy of the reference for one participant, per test run and their mean, on the same
    rows and vertices as every method (a constant target vertex scores 0)."""
    return accuracy_runs(reference, target, runs)


def mapped_reference(reference: np.ndarray, mapping: sp.csr_matrix) -> np.ndarray:
    """The reference passed through the participant's spatial map.

    ``reference``: (M, V) stacked test-run reference. ``mapping``: the participant's existing
    searchlight map from spatial personalization, fitted on calibration data only. The map acts on
    each row separately, so stacking the runs before mapping changes nothing.
    """
    from methods.spatial_personalization import apply_map
    return apply_map(reference, mapping)


# ----------------------------------------------------------------------------- cortical maps

def participant_map(prediction: Mapping[str, np.ndarray], target: Mapping[str, np.ndarray],
                    runs: Sequence[str]) -> np.ndarray:
    """(V,) map of one participant and method: the per-vertex correlation of each test run,
    averaged over the test runs. Its mean over vertices equals the method's accuracy."""
    return np.stack([vertex_pearson(prediction[r], target[r]) for r in runs]).mean(axis=0)


def family_equal_map(maps: np.ndarray, families: Sequence[str]) -> np.ndarray:
    """Full-cohort HCP group map: average the (n, V) participant maps within each family unit,
    then equally across units. Its mean over vertices equals the family-equal mean accuracy."""
    m = np.asarray(maps, dtype=np.float64)
    f = np.asarray(families, dtype=str)
    units = np.unique(f)
    return np.stack([m[f == u].mean(axis=0) for u in units]).mean(axis=0)


def participant_equal_map(maps: np.ndarray) -> np.ndarray:
    """Spacetop (and 30-person HCP) group map: the mean of the (n, V) participant maps."""
    return np.asarray(maps, dtype=np.float64).mean(axis=0)


def gain_map(personalized_map: np.ndarray, shared_map: np.ndarray) -> np.ndarray:
    """The gain map: ridge personalization's group map minus the shared readout's. Both group maps
    are linear averages, so this equals the group average of the participants' gain maps."""
    return np.asarray(personalized_map, dtype=np.float64) - np.asarray(shared_map, dtype=np.float64)


def fraction_gain_positive(gain_maps: np.ndarray, families: Sequence[str] | None = None) -> np.ndarray:
    """Per vertex, the fraction of participants (or, with ``families``, of family units after
    averaging within each unit) whose gain is above zero."""
    g = np.asarray(gain_maps, dtype=np.float64)
    if families is not None:
        f = np.asarray(families, dtype=str)
        g = np.stack([g[f == u].mean(axis=0) for u in np.unique(f)])
    return (g > 0).mean(axis=0)


def map_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Descriptive Pearson correlation between two group maps over the 18,954 valid vertices."""
    return float(np.corrcoef(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))[0, 1])
