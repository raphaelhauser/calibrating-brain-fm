"""Shared readout and ridge personalization, the two ridge steps behind most of the paper's numbers.

This module implements the Methods sections on the shared readout, ridge personalization and
calibration amounts, in HCP and in Spacetop, with the comparison against another person's
correction and the full-cohort summaries. A shared readout is a ridge regression from the
standardized 2,048-dimensional representation to the group response of one outer fold. Ridge
personalization adds a second ridge regression, the personal correction, from the same features
to the participant's residual from the shared prediction. The functions take arrays, and only
``load_hcp_calibration`` opens a file. In the analyses, every fitted prediction was saved and hashed before any test target was
read, and a separate driver on the data host loaded targets and wrote only aggregates.

Row conventions
---------------
Arrays hold one row per retained second and one column per valid vertex or feature. HCP
calibration rows are MOVIE1 followed by MOVIE2 (698 + 720 = 1,418 rows), and the test rows are
MOVIE3 and MOVIE4 (692 and 703). Spacetop rows are the 13 runs of sessions 1 to 4 in acquisition
order, with 2,907 calibration rows in sessions 1 and 2 and 1,820 test rows in sessions 3 and 4.
``hcp_layout`` and ``spacetop_layout`` give the run, clip and session label of every row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from methods.common import (
    AMOUNT_FRACTIONS, AMOUNTS, GRID, HCP_CALIBRATION_RUNS, HCP_TEST_RUNS, LAG, RidgeBasis, accuracy,
    accuracy_runs, family_equal_summary, load_target, log_budget_area, nested_amount_rows,
    participant_equal_summary, select_penalty, standardize_features)

# ----------------------------------------------------------------------------- stimulus layout

#: Ordinary clips of each HCP 7T movie run as stimulus-second windows [start, end) from run start.
#: A clip contributes the response rows start + LAG to end - 1, so end - start - LAG rows. Fixation
#: periods and the repeated test-retest clip lie outside these windows and are never used.
HCP_CLIPS = {
    "MOVIE1": ((20, 265), (285, 506), (526, 714), (734, 798)),
    "MOVIE2": ((20, 247), (267, 526), (546, 795)),
    "MOVIE3": ((20, 200), (220, 405), (425, 629), (649, 792)),
    "MOVIE4": ((20, 252), (272, 503), (523, 778)),
}

SPACETOP_CALIBRATION_SESSIONS = ("ses-01", "ses-02")
SPACETOP_TEST_SESSIONS = ("ses-03", "ses-04")
#: Retained one-second rows of every clip of every Spacetop run, in presentation order. Rows were
#: already aligned to the participant's logged clip onsets and paired at the 5-s lag.
SPACETOP_CLIP_ROWS = {
    "ses-01/01": (46, 192, 54, 32), "ses-01/02": (51, 237, 24), "ses-01/03": (100, 53, 14, 130),
    "ses-01/04": (136, 333),
    "ses-02/01": (20, 65, 105, 24), "ses-02/02": (113, 202, 197, 171), "ses-02/03": (110, 173, 20, 56),
    "ses-02/04": (41, 41, 140, 27),
    "ses-03/01": (205, 14, 24, 117), "ses-03/02": (142, 80, 190, 29), "ses-03/03": (99, 68, 190),
    "ses-04/01": (44, 173, 50, 141), "ses-04/02": (32, 68, 133, 21),
}
#: Labeled seconds of each Spacetop calibration amount and the rows taken from sessions 1 and 2.
#: 2,907 s is every calibration row and is a separate endpoint outside the log-budget area.
SPACETOP_AMOUNT_ROWS = {91: (46, 45), 356: (178, 178), 710: (355, 355), 1418: (709, 709), 2907: (1402, 1505)}


@dataclass(frozen=True)
class Layout:
    """Labels of every row of a stacked set of runs.

    ``run`` (T,) run key, ``clip`` (T,) index of the clip within its run (0 is the first retained
    clip), ``session`` (T,) session key (in HCP each run is its own session).
    """

    run: np.ndarray
    clip: np.ndarray
    session: np.ndarray

    def rows_of(self, runs: Iterable[str]) -> np.ndarray:
        return np.isin(self.run, list(runs))


def hcp_clip_lengths(run: str) -> list[int]:
    """Retained rows of each ordinary clip of an HCP run."""
    return [end - start - LAG for start, end in HCP_CLIPS[run]]


def hcp_layout(runs: Sequence[str] = HCP_CALIBRATION_RUNS) -> Layout:
    """Row labels of HCP runs stacked in the given order."""
    run, clip = [], []
    for r in runs:
        for k, n in enumerate(hcp_clip_lengths(r)):
            run += [r] * n
            clip += [k] * n
    run_arr = np.asarray(run)
    return Layout(run=run_arr, clip=np.asarray(clip), session=run_arr)


def spacetop_layout(sessions: Sequence[str] = SPACETOP_CALIBRATION_SESSIONS + SPACETOP_TEST_SESSIONS) -> Layout:
    """Row labels of the Spacetop runs of the given sessions, in acquisition order."""
    run, clip, session = [], [], []
    for key, lengths in SPACETOP_CLIP_ROWS.items():
        ses = key.split("/")[0]
        if ses not in sessions:
            continue
        for k, n in enumerate(lengths):
            run += [key] * n
            clip += [k] * n
            session += [ses] * n
    return Layout(run=np.asarray(run), clip=np.asarray(clip), session=np.asarray(session))


def validation_sets(layout: Layout, runs: Sequence[str]) -> list[np.ndarray]:
    """Validation rows of the shared readout: the second retained clip of each calibration run,
    one boolean mask per run.

    In HCP these are the second clips of MOVIE1 and MOVIE2 (216 + 254 = 470 rows), which leaves
    948 training rows. In Spacetop they are the second retained clip of each of the eight
    calibration runs (1,296 rows), which leaves 1,611 training rows.
    """
    return [(layout.run == r) & (layout.clip == 1) for r in runs]


def hcp_amount_rows(fraction: float, runs: Sequence[str] = HCP_CALIBRATION_RUNS) -> np.ndarray:
    """Rows of the stacked HCP calibration runs kept at one amount: the first ceil(f L) rows of
    every clip of L rows, training and validation clips alike. f = 1/16, 1/4, 1/2 and 1 give
    45 + 46, 175 + 181, 350 + 360 and 698 + 720 rows. The amounts are nested."""
    return np.concatenate([nested_amount_rows(hcp_clip_lengths(r), fraction) for r in runs])


def spacetop_amount_rows(layout: Layout, seconds: int) -> np.ndarray:
    """Rows of the Spacetop calibration layout kept at one amount: in each calibration session,
    the first n rows in presentation order, that is whole clips in a fixed order and then the
    start of the next clip, with n from ``SPACETOP_AMOUNT_ROWS``. The amounts are nested."""
    mask = np.zeros(layout.run.size, dtype=bool)
    for ses, n in zip(SPACETOP_CALIBRATION_SESSIONS, SPACETOP_AMOUNT_ROWS[seconds]):
        rows = np.flatnonzero(layout.session == ses)
        if rows.size < n:
            raise ValueError(f"{ses} has {rows.size} rows, fewer than {n}")
        mask[rows[:n]] = True
    return mask


# ----------------------------------------------------------------------------- features and groups

def stack(arrays: Mapping[str, np.ndarray], runs: Sequence[str]) -> np.ndarray:
    return np.concatenate([np.asarray(arrays[r], dtype=np.float64) for r in runs])


def unstack(array: np.ndarray, lengths: Mapping[str, int], runs: Sequence[str]) -> dict[str, np.ndarray]:
    out, start = {}, 0
    for r in runs:
        out[r] = array[start:start + lengths[r]]
        start += lengths[r]
    if start != array.shape[0]:
        raise ValueError("row count differs from the runs' lengths")
    return out


def standardize_runs(features: Mapping[str, np.ndarray], calibration_runs: Sequence[str]) -> dict[str, np.ndarray]:
    """Standardize the features of every run with the mean and SD of each feature over the
    calibration runs' rows (HCP: all 1,418 calibration rows).

    The scaling is computed once and serves every method and calibration amount, so a smaller
    amount still uses the statistics of all calibration seconds.
    """
    runs = list(features)
    x = stack(features, runs)
    cal = np.concatenate([np.full(len(features[r]), r in calibration_runs) for r in runs])
    return unstack(standardize_features(x, cal), {r: len(features[r]) for r in runs}, runs)


class GroupResponse:
    """Fold-excluded group means from running sums.

    Add each cohort participant's response with their outer fold, then ``outside(k)`` returns
    (sum over everyone minus sum over fold k) / (n minus n_k), the mean response of every
    participant outside fold k. Folds hold whole family units, so in HCP the group response of a
    participant's fold never contains a relative. Only sums are kept in memory.
    """

    def __init__(self):
        self.total = None
        self.by_fold: dict[int, np.ndarray] = {}
        self.counts: dict[int, int] = {}

    def add(self, fold: int, response: np.ndarray) -> None:
        y = np.asarray(response, dtype=np.float64)
        if self.total is None:
            self.total = np.zeros_like(y)
        self.total += y
        if fold not in self.by_fold:
            self.by_fold[fold] = np.zeros_like(y)
            self.counts[fold] = 0
        self.by_fold[fold] += y
        self.counts[fold] += 1

    def n_outside(self, fold: int) -> int:
        return sum(self.counts.values()) - self.counts.get(fold, 0)

    def outside(self, fold: int) -> np.ndarray:
        own = self.by_fold.get(fold, 0.0)
        return (self.total - own) / self.n_outside(fold)


# ----------------------------------------------------------------------------- the two ridge steps

class SharedReadout:
    """Ridge from standardized features to the group response of one outer fold.

    Inputs: ``x_cal`` (N, F) standardized calibration features, ``g_cal`` (N, V) group response on
    the same rows, ``train`` (N,) bool training rows, ``validation`` a list of (N,) bool masks,
    one per calibration run. The ridge is fitted on the training rows. For every penalty of the
    grid, the score is the mean over the validation masks of the accuracy of the prediction of
    the group response on that mask. One penalty for all vertices is chosen, ties to the smaller,
    and the readout is not refitted on the validation rows. The chosen penalty was 10^5 in every
    fold of both cohorts.
    """

    def __init__(self, x_cal: np.ndarray, g_cal: np.ndarray, train: np.ndarray,
                 validation: Sequence[np.ndarray], grid: tuple[float, ...] = GRID):
        self.basis = RidgeBasis(x_cal[train])
        self.fitted = self.basis.fit(g_cal[train])
        projected = [self.basis.project(x_cal[m]) for m in validation]
        self.scores = [float(np.mean([accuracy(self.basis.predict(b, self.fitted, a), g_cal[m])
                                      for b, m in zip(projected, validation)])) for a in grid]
        self.alpha, self.at_edge = select_penalty(self.scores, grid)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.basis.predict(self.basis.project(x), self.fitted, self.alpha)


@dataclass
class Correction:
    """A fitted personal correction: the chosen penalty, whether it lies at a grid edge, the
    cross-validation score of every penalty and the refitted ridge."""

    alpha: float
    at_edge: bool
    scores: list[float]
    fitted: tuple[np.ndarray, np.ndarray]


class CorrectionDesign:
    """Participant-independent part of the personal correction at one calibration amount.

    Inputs: ``x_cal`` (N, F) standardized calibration features, ``rows`` (N,) bool rows of the
    amount, ``group`` (N,) label of the unit left out in cross-validation (the calibration run in
    HCP, the calibration session in Spacetop), ``units`` the order of those labels, ``x_test``
    optional (M, F) test features. The ridge factorizations depend on the rows alone, so one
    design serves every participant of the cohort at that amount.
    """

    def __init__(self, x_cal: np.ndarray, rows: np.ndarray, group: np.ndarray, units: Sequence[str],
                 x_test: np.ndarray | None = None):
        self.rows, self.group, self.units = np.asarray(rows, bool), np.asarray(group), tuple(units)
        self.inner = {}
        for u in self.units:
            fit_rows = self.rows & (self.group != u)
            held = self.rows & (self.group == u)
            basis = RidgeBasis(x_cal[fit_rows])
            self.inner[u] = (fit_rows, held, basis, basis.project(x_cal[held]))
        self.refit = RidgeBasis(x_cal[self.rows])
        self.test = None if x_test is None else self.refit.project(x_test)

    def fit(self, y_cal: np.ndarray, shared_cal: np.ndarray, grid: tuple[float, ...] = GRID) -> Correction:
        """Fit the correction to the participant's residual y - shared on the amount's rows.

        ``y_cal`` and ``shared_cal`` are (N, V) on the same calibration rows as ``x_cal``. The
        shared prediction covers all calibration rows, including the shared readout's own
        training clips. For each unit in turn, the correction is fitted on the amount's rows of
        the other unit and the score is the accuracy of shared + correction on the amount's rows
        of the held unit. In Spacetop the held unit is a whole session, so one correlation per
        vertex runs over all four of its runs. Scores are averaged over the two directions, one
        penalty for all vertices is chosen, ties to the smaller, and the correction is refitted
        on the amount's rows of both units.
        """
        y = np.asarray(y_cal, dtype=np.float64)
        s = np.asarray(shared_cal, dtype=np.float64)
        scores = np.zeros(len(grid))
        for u in self.units:
            fit_rows, held, basis, projected = self.inner[u]
            fitted = basis.fit(y[fit_rows] - s[fit_rows])
            for j, a in enumerate(grid):
                scores[j] += accuracy(basis.predict(projected, fitted, a) + s[held], y[held]) / len(self.units)
        alpha, at_edge = select_penalty(scores, grid)
        fitted = self.refit.fit(y[self.rows] - s[self.rows])
        return Correction(alpha=alpha, at_edge=at_edge, scores=[float(v) for v in scores], fitted=fitted)

    def predict(self, correction: Correction, x: np.ndarray | None = None) -> np.ndarray:
        """The correction on new rows (default: the ``x_test`` given at construction)."""
        projected = self.test if x is None else self.refit.project(x)
        if projected is None:
            raise ValueError("no test features were given")
        return self.refit.predict(projected, correction.fitted, correction.alpha)


# ----------------------------------------------------------------------------- HCP and Spacetop wiring

def hcp_shared_readout(x_std: Mapping[str, np.ndarray], g_cal: Mapping[str, np.ndarray],
                       grid: tuple[float, ...] = GRID) -> tuple[SharedReadout, np.ndarray, dict[str, np.ndarray]]:
    """The HCP shared readout of one outer fold.

    ``x_std``: standardized features of MOVIE1 to MOVIE4 (from ``standardize_runs``).
    ``g_cal``: the fold's group response on MOVIE1 and MOVIE2. Returns the readout, its stacked
    prediction on the 1,418 calibration rows and its prediction of each test run.
    """
    cal = HCP_CALIBRATION_RUNS
    lay = hcp_layout(cal)
    val = validation_sets(lay, cal)
    readout = SharedReadout(stack(x_std, cal), stack(g_cal, cal), ~np.any(val, axis=0), val, grid)
    return (readout, readout.predict(stack(x_std, cal)),
            {r: readout.predict(x_std[r]) for r in HCP_TEST_RUNS})


def hcp_correction_designs(x_std: Mapping[str, np.ndarray],
                           fractions: Sequence[float] = AMOUNT_FRACTIONS) -> dict[int, CorrectionDesign]:
    """One correction design per HCP amount, keyed by labeled seconds (91, 356, 710, 1418).

    Cross-validation leaves one calibration run out. The test projection stacks MOVIE3 and MOVIE4.
    """
    cal = HCP_CALIBRATION_RUNS
    lay = hcp_layout(cal)
    x_cal, x_test = stack(x_std, cal), stack(x_std, HCP_TEST_RUNS)
    out = {}
    for f in fractions:
        rows = hcp_amount_rows(f, cal)
        out[int(rows.sum())] = CorrectionDesign(x_cal, rows, lay.run, cal, x_test)
    return out


def spacetop_shared_readout(x_std: np.ndarray, g_cal: np.ndarray, layout: Layout,
                            grid: tuple[float, ...] = GRID) -> tuple[SharedReadout, np.ndarray, np.ndarray]:
    """The Spacetop shared readout of one outer fold.

    ``x_std``: (4727, 2048) features of all Spacetop rows standardized over the 2,907 calibration
    rows. ``g_cal``: (2907, V) mean calibration response of the participants outside the fold
    (63 or 64 people). ``layout``: ``spacetop_layout()`` over all four sessions. Returns the
    readout, its prediction on the calibration rows and its prediction on the 1,820 test rows.
    """
    cal = np.isin(layout.session, SPACETOP_CALIBRATION_SESSIONS)
    lay_c = Layout(layout.run[cal], layout.clip[cal], layout.session[cal])
    cal_runs = list(dict.fromkeys(lay_c.run))
    val = validation_sets(lay_c, cal_runs)
    x_cal = x_std[cal]
    readout = SharedReadout(x_cal, g_cal, ~np.any(val, axis=0), val, grid)
    return readout, readout.predict(x_cal), readout.predict(x_std[~cal])


def spacetop_correction_designs(x_std: np.ndarray, layout: Layout,
                                seconds: Sequence[int] = tuple(SPACETOP_AMOUNT_ROWS)) -> dict[int, CorrectionDesign]:
    """One correction design per Spacetop amount. Cross-validation leaves one calibration session
    out, so a different day is held out rather than a run."""
    cal = np.isin(layout.session, SPACETOP_CALIBRATION_SESSIONS)
    lay_c = Layout(layout.run[cal], layout.clip[cal], layout.session[cal])
    return {s: CorrectionDesign(x_std[cal], spacetop_amount_rows(lay_c, s), lay_c.session,
                                SPACETOP_CALIBRATION_SESSIONS, x_std[~cal]) for s in seconds}


# ----------------------------------------------------------------------------- comparisons and summaries

def other_person_accuracy(target: Mapping[str, np.ndarray], shared: Mapping[str, np.ndarray],
                          donor_corrections: Sequence[Mapping[str, np.ndarray]], runs: Sequence[str]) -> dict[str, float]:
    """Accuracy of another person's correction applied to the participant's own shared prediction,
    averaged over donors, per test run and for the mean over runs.

    Donors are same-fold participants from other family units (``common.nonrelative_donors``),
    so they share the participant's shared readout, and shared + donor correction equals the
    donor's own ridge personalization prediction. The 30-person analyses used the other
    evaluation participants of the fold (5 to 8, each from a different family unit). The full
    cohort used every same-fold nonrelative (HCP) or every other member of the fold (Spacetop).
    Own minus other is ``accuracy_runs(own)["mean"] - other["mean"]``.
    """
    scores = [accuracy_runs({r: shared[r] + c[r] for r in runs}, target, runs) for c in donor_corrections]
    return {k: float(np.mean([s[k] for s in scores])) for k in (*runs, "mean")}


def learning_curve_area(personalized: np.ndarray, shared: np.ndarray, seconds: Sequence[int] = AMOUNTS) -> np.ndarray:
    """Per-participant normalized log-budget area of ridge personalization minus the shared readout.

    ``personalized``: (n, 4) accuracies at 91, 356, 710 and 1,418 s. ``shared``: (n,) accuracy
    of the shared readout, the same at every amount because it never changes with the amount.
    The 2,907-s Spacetop amount is not part of the area.
    """
    diff = np.asarray(personalized, dtype=np.float64) - np.asarray(shared, dtype=np.float64)[:, None]
    return log_budget_area(diff, seconds)


def full_cohort_contrast(values, families, seed: int) -> dict:
    """Full-cohort HCP summary of one paired contrast: the family-equal primary (seed) and the
    participant-equal sensitivity analysis (seed + 10,000)."""
    return {"family_equal": family_equal_summary(values, families, seed),
            "participant_equal": participant_equal_summary(values, families, seed + 10_000)}


# ----------------------------------------------------------------------------- one participant

def personalize(designs: Mapping[int, CorrectionDesign], y_cal: np.ndarray, shared_cal: np.ndarray,
                shared_test: np.ndarray, grid: tuple[float, ...] = GRID) -> dict[int, dict]:
    """Ridge personalization of one participant at every amount of ``designs``.

    ``y_cal``: (N, V) the participant's calibration response. ``shared_cal`` and ``shared_test``:
    the fold's shared prediction on the calibration rows and on the stacked test rows. The shared
    readout and the feature scaling are the same at every amount. Only the correction's rows and
    penalty change. Returns, per amount in labeled seconds, the penalty, the grid-edge flag and
    the test prediction shared + correction. In the analyses these predictions were written and
    hashed before any test target existed or was read.
    """
    out = {}
    for seconds, design in designs.items():
        c = design.fit(y_cal, shared_cal, grid)
        out[seconds] = {"alpha": c.alpha, "at_edge": c.at_edge,
                        "prediction": np.asarray(shared_test, dtype=np.float64) + design.predict(c)}
    return out


def load_hcp_calibration(root: Path, participant: str) -> np.ndarray:
    """A participant's MOVIE1 and MOVIE2 targets stacked into (1418, V), from ``methods.common``'s layout."""
    return stack({r: load_target(root, participant, r) for r in HCP_CALIBRATION_RUNS}, HCP_CALIBRATION_RUNS)
