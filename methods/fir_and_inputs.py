"""Comparators built on TRIBE v2's input features: the input-feature baseline and the individual FIR model.

This module implements the Methods sections on the input-feature baseline and the individual
finite-impulse-response (FIR) encoding model. The baseline refits the shared readout and the
personal correction of ``methods.ridge_personalization`` on the 11,008 standardized input
features at the single 5-s lag, with the same grid and selection rules. The FIR model is a
conventional encoding model of one participant: a ridge regression from the input features at
delays of 3 to 7 s (55,040 columns) to that participant's own response, with one penalty per
vertex. A single-delay version uses the 5-s lag alone. Neither the FIR model nor its single-delay
version uses another participant's data. The functions take arrays and open no file.

Feature grids
-------------
The baseline uses the input features on the retained rows, like every other method. The FIR
design also needs stimulus seconds that the 5-s pairing never uses (the last seconds of each
clip at delays of 3 and 4 s), so it takes each run's input features on its full stimulus-second
grid: row i holds second i from run start, for every second of the run.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from methods.common import AMOUNT_FRACTIONS, GRID, HCP_CALIBRATION_RUNS, HCP_TEST_RUNS, LAG, RidgeBasis, vertex_pearson
from methods.ridge_personalization import (
    HCP_CLIPS, hcp_amount_rows, hcp_correction_designs, hcp_shared_readout, personalize, standardize_runs)

#: Delays of the FIR model in seconds, and of its single-delay version.
FIR_DELAYS = (3, 4, 5, 6, 7)
SINGLE_DELAY = (LAG,)


# ----------------------------------------------------------------------------- input-feature baseline

def input_feature_baseline(inputs: Mapping[str, np.ndarray], g_cal: Mapping[str, np.ndarray],
                           y_cal: np.ndarray, fractions: Sequence[float] = (1.0,),
                           grid: tuple[float, ...] = GRID) -> dict:
    """The shared readout and ridge personalization refitted on the input features, in HCP.

    ``inputs``: (T, 11008) input features of MOVIE1 to MOVIE4 on the retained rows (stimulus
    second t paired with response t + 5). ``g_cal``: the fold's group response on MOVIE1 and
    MOVIE2. ``y_cal``: (1418, V) the participant's stacked calibration response. The features are
    standardized over the 1,418 calibration rows. The shared readout is fitted on the 948 training
    rows with its penalty chosen on the two validation clips, and the correction's penalty is
    chosen by leaving one calibration run out and then refitted. This is the arithmetic of
    ``methods.ridge_personalization`` with only the feature set changed. Returns the shared
    readout's penalty, its stacked MOVIE3 and MOVIE4 prediction and the personalization result
    of ``personalize`` at each amount (the paper reports 1,418 s).
    """
    x_std = standardize_runs(inputs, HCP_CALIBRATION_RUNS)
    readout, s_cal, s_test = hcp_shared_readout(x_std, g_cal, grid)
    shared_test = np.concatenate([s_test[r] for r in HCP_TEST_RUNS])
    designs = hcp_correction_designs(x_std, fractions)
    return {"shared_alpha": readout.alpha, "shared": shared_test,
            "personalized": personalize(designs, y_cal, s_cal, shared_test, grid)}


# ----------------------------------------------------------------------------- FIR design

def response_rows(run: str, clips: Mapping[str, Sequence[tuple[int, int]]] = HCP_CLIPS) -> np.ndarray:
    """Response seconds of a run's retained rows: start + LAG to end - 1 of each clip."""
    return np.concatenate([np.arange(a + LAG, b) for a, b in clips[run]])


def clip_onsets(run: str, clips: Mapping[str, Sequence[tuple[int, int]]] = HCP_CLIPS) -> np.ndarray:
    """For each retained row of a run, the first stimulus second of its clip."""
    return np.concatenate([np.full(b - a - LAG, a) for a, b in clips[run]])


def clip_ends(run: str, clips: Mapping[str, Sequence[tuple[int, int]]] = HCP_CLIPS) -> np.ndarray:
    return np.concatenate([np.full(b - a - LAG, b) for a, b in clips[run]])


def standardize_grids(grids: Mapping[str, np.ndarray], calibration_runs: Sequence[str] = HCP_CALIBRATION_RUNS,
                      clips: Mapping[str, Sequence[tuple[int, int]]] = HCP_CLIPS) -> dict[str, np.ndarray]:
    """Standardize full-grid input features with the mean and SD over the 1,418 calibration
    stimulus seconds of the 5-s pairing, that is the seconds start to end - LAG - 1 of every
    calibration clip. This is the scaling of the input-feature baseline, applied to every second
    of every run. A feature with SD below 1e-8 keeps SD 1."""
    pool = np.concatenate([np.asarray(grids[r], dtype=np.float64)[response_rows(r, clips) - LAG]
                           for r in calibration_runs])
    mu, sd = pool.mean(axis=0), pool.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return {r: (np.asarray(g, dtype=np.float64) - mu) / sd for r, g in grids.items()}


def fir_design(z_run: np.ndarray, run: str, delays: Sequence[int] = FIR_DELAYS,
               clips: Mapping[str, Sequence[tuple[int, int]]] = HCP_CLIPS) -> np.ndarray:
    """(retained rows, len(delays) x F) FIR design of one run.

    ``z_run``: standardized features on the run's stimulus-second grid. Row t (a response second)
    and delay d hold z_run[t - d], so the 5-s column block is the input-feature baseline's design.
    A cell whose second t - d precedes its clip's first stimulus second is set to 0, the
    calibration mean after standardization. With delays of 3 to 7 s this happens at the first one
    or two rows of each clip for delays of 6 and 7 s. A delay never reaches past the clip's end.
    """
    rows, onset, end = response_rows(run, clips), clip_onsets(run, clips), clip_ends(run, clips)
    f = z_run.shape[1]
    out = np.zeros((len(rows), len(delays) * f), dtype=np.float64)
    for k, d in enumerate(delays):
        sec = rows - d
        if np.any(sec >= end):
            raise ValueError("a delay reaches past its clip's end")
        ok = sec >= onset
        out[ok, k * f:(k + 1) * f] = z_run[sec[ok]]
    return out


def missing_cells(run: str, delays: Sequence[int] = FIR_DELAYS,
                  clips: Mapping[str, Sequence[tuple[int, int]]] = HCP_CLIPS) -> int:
    """Number of (row, delay) cells that reach before their clip's start and are set to 0."""
    rows, onset = response_rows(run, clips), clip_onsets(run, clips)
    return int(sum(int(np.sum(rows - d < onset)) for d in delays))


# ----------------------------------------------------------------------------- per-vertex ridge

class ProjectedRidge:
    """A ridge path fitted on one design, with the rows to predict projected once.

    The factorization depends on the design alone, so one instance serves every participant.
    ``predict`` can restrict the output to a subset of vertices, each predicted at one penalty.
    """

    def __init__(self, x_train: np.ndarray, x_predict: np.ndarray):
        basis = RidgeBasis(x_train)
        self.basis = basis
        self.projected = basis.project(x_predict)

    def fit(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.basis.fit(y)

    def predict(self, fitted: tuple[np.ndarray, np.ndarray], alpha: float, cols: np.ndarray | None = None) -> np.ndarray:
        a, ym = fitted
        if cols is not None:
            a, ym = a[:, cols], ym[cols]
        s = self.basis.s
        return (self.projected * (s / (s ** 2 + alpha))) @ a + ym


def prepare_fir(designs: Mapping[str, np.ndarray], fraction: float = 1.0,
                calibration_runs: Sequence[str] = HCP_CALIBRATION_RUNS,
                test_runs: Sequence[str] = HCP_TEST_RUNS) -> tuple[dict, ProjectedRidge, dict[str, np.ndarray]]:
    """Participant-independent ridge paths of one calibration amount.

    ``designs``: FIR design of every run (``fir_design``). Returns the two leave-one-run-out paths
    keyed by the left-out run (each fitted on the other run's rows of the amount and projecting
    the left-out run's rows of the amount), the refit on both runs' rows of the amount projecting
    the stacked test runs, and the amount's row mask of each calibration run.
    """
    first, second = calibration_runs
    masks = {r: hcp_amount_rows(fraction, (r,)) for r in calibration_runs}
    x = {r: designs[r][masks[r]] for r in calibration_runs}
    loro = {second: ProjectedRidge(x[first], x[second]), first: ProjectedRidge(x[second], x[first])}
    refit = ProjectedRidge(np.concatenate([x[r] for r in calibration_runs]),
                           np.concatenate([designs[r] for r in test_runs]))
    return loro, refit, masks


def fit_vertexwise(loro: Mapping[str, ProjectedRidge], refit: ProjectedRidge, y_blocks: Mapping[str, np.ndarray],
                   calibration_runs: Sequence[str] = HCP_CALIBRATION_RUNS,
                   grid: tuple[float, ...] = GRID) -> tuple[np.ndarray, np.ndarray]:
    """Fit a participant with one penalty per vertex, chosen by leaving one calibration run out.

    ``y_blocks``: the participant's response on the amount's rows of each calibration run, (n_r, V).
    For each left-out run, the ridge is fitted on the other run and each vertex's Pearson
    correlation on the left-out run is computed at every penalty (a constant column scores 0).
    Each vertex takes the penalty with the best mean over both directions, ties to the smaller.
    The model is refitted on both runs and each vertex is predicted at its own penalty. Returns
    the (test rows, V) prediction and each vertex's selected grid index.
    """
    v = next(iter(y_blocks.values())).shape[1]
    score = np.zeros((len(grid), v))
    for left_out, path in loro.items():
        train = [r for r in calibration_runs if r != left_out]
        fitted = path.fit(np.concatenate([y_blocks[r] for r in train]))
        for j, alpha in enumerate(grid):
            score[j] += vertex_pearson(path.predict(fitted, alpha), y_blocks[left_out]) / len(loro)
    sel = np.argmax(score, axis=0)           # the first maximum: the smaller penalty on ties
    fitted = refit.fit(np.concatenate([y_blocks[r] for r in calibration_runs]))
    pred = np.empty((refit.projected.shape[0], v))
    for j in np.unique(sel):
        cols = sel == j
        pred[:, cols] = refit.predict(fitted, grid[j], cols)
    return pred, sel.astype(np.int8)


def individual_fir(grids: Mapping[str, np.ndarray], y_cal: Mapping[str, np.ndarray],
                   delays: Sequence[int] = FIR_DELAYS, fractions: Sequence[float] = AMOUNT_FRACTIONS,
                   grid: tuple[float, ...] = GRID) -> dict[int, dict]:
    """The individual FIR model (``delays=FIR_DELAYS``) or its single-delay version
    (``delays=SINGLE_DELAY``) for one participant, at each calibration amount.

    ``grids``: raw input features of MOVIE1 to MOVIE4 on each run's stimulus-second grid.
    ``y_cal``: the participant's MOVIE1 and MOVIE2 responses on the retained rows, (n_r, V). The
    features are standardized over the 1,418 calibration stimulus seconds at every amount. Returns,
    per amount in labeled seconds, the stacked MOVIE3 and MOVIE4 prediction and the per-vertex
    penalty index. For many participants, call ``prepare_fir`` once per amount and reuse it.
    """
    z = standardize_grids(grids)
    designs = {r: fir_design(z[r], r, delays) for r in (*HCP_CALIBRATION_RUNS, *HCP_TEST_RUNS)}
    out = {}
    for f in fractions:
        loro, refit, masks = prepare_fir(designs, f)
        blocks = {r: np.asarray(y_cal[r], dtype=np.float64)[masks[r]] for r in HCP_CALIBRATION_RUNS}
        pred, sel = fit_vertexwise(loro, refit, blocks, grid=grid)
        out[int(sum(m.sum() for m in masks.values()))] = {"prediction": pred, "penalty_index": sel}
    return out
