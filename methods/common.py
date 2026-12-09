"""Shared definitions for every method: data contract, accuracy, ridge solver and statistics.

Everything here is pure NumPy and runs without data. The functions are the arithmetic that produced
the released aggregates; the scripts that loaded participant data around them ran on an authorized
host and are not part of this release.

Data contract
-------------
Participant data are not distributed. A user with HCP or Spacetop access passes the method functions
a directory path, or sets the ``CBFM_DATA`` environment variable to it. The directory is laid out as

    features/<run>.npz             stimulus features of one run, one row per retained second,
                                   arrays ``representation`` (T, 2048) and ``inputs`` (T, 11008),
                                   and ``inputs_grid`` (S, 11008), the input features of every
                                   stimulus second of the run from its start, which the FIR model
                                   needs for delays that reach past the 5-s pairing
    targets/<participant>/<run>.npy  response of one participant and run, (T, 18954) float32,
                                   valid fsaverage5 vertices only, rows aligned to the features
                                   (stimulus second t paired with response second t + 5)
    folds.csv                      columns ``participant``, ``family``, ``fold`` (1 to 5)
    valid_mask.npy                 (20484,) bool, the 18,954 vertices outside the medial wall

The fold table is an input: it was fixed once, before any of these analyses, with every family unit
inside one fold and the five folds approximately balanced by participant count. ``check_family_folds`` verifies
those two properties.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

#: Ridge penalties searched by every ridge step: 10^0 to 10^10 in powers of ten.
GRID = tuple(float(10.0 ** k) for k in range(0, 11))
#: Bootstrap and sign-flip draws.
N_DRAWS = 10_000
#: fsaverage5 vertices, and those outside the medial wall that are fitted and scored.
N_MESH, N_VALID = 20484, 18954
#: Stimulus second t is paired with the response at t + LAG seconds, within each clip.
LAG = 5
HCP_CALIBRATION_RUNS = ("MOVIE1", "MOVIE2")
HCP_TEST_RUNS = ("MOVIE3", "MOVIE4")
#: Labeled calibration seconds of the four nested calibration amounts.
AMOUNTS = (91, 356, 710, 1418)
AMOUNT_FRACTIONS = (1 / 16, 1 / 4, 1 / 2, 1.0)


# ----------------------------------------------------------------------------- data contract

def data_root(cli_value: str | None = None) -> Path:
    """The data directory from an explicit path or ``CBFM_DATA``; refuses to guess a default."""
    value = cli_value or os.environ.get("CBFM_DATA")
    if not value:
        raise SystemExit("pass a data directory or set the CBFM_DATA environment variable to it")
    root = Path(value).expanduser()
    if not root.is_dir():
        raise SystemExit(f"data directory not found: {root}")
    return root


def load_features(root: Path, run: str, kind: str = "representation") -> np.ndarray:
    with np.load(root / "features" / f"{run}.npz", allow_pickle=False) as f:
        return np.asarray(f[kind], dtype=np.float64)


def load_target(root: Path, participant: str, run: str) -> np.ndarray:
    return np.asarray(np.load(root / "targets" / participant / f"{run}.npy"), dtype=np.float64)


def load_folds(path: Path) -> tuple[dict[str, int], dict[str, str]]:
    """Fold and family unit of every participant from ``folds.csv``."""
    folds, families = {}, {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            folds[row["participant"]] = int(row["fold"])
            families[row["participant"]] = row["family"]
    return folds, families


def check_family_folds(folds: Mapping[str, int], families: Mapping[str, str], n_folds: int = 5,
                       max_imbalance: int = 3) -> None:
    """Every family unit lies in one fold, and fold sizes differ by at most ``max_imbalance``."""
    seen: dict[str, int] = {}
    for p, fam in families.items():
        if seen.setdefault(fam, folds[p]) != folds[p]:
            raise ValueError(f"family unit {fam} is split across folds")
    sizes = [sum(1 for f in folds.values() if f == k) for k in range(1, n_folds + 1)]
    if min(sizes) == 0 or max(sizes) - min(sizes) > max_imbalance:
        raise ValueError(f"unbalanced folds: {sizes}")


def nonrelative_donors(folds: Mapping[str, int], families: Mapping[str, str]) -> dict[str, list[str]]:
    """For each participant, every other participant of the same fold from a different family unit.

    Comparisons with another person apply a donor's correction, map or model to the participant's
    own shared prediction. Same-fold donors share the participant's shared readout.
    """
    labels = sorted(folds)
    return {p: [q for q in labels if q != p and folds[q] == folds[p] and families[q] != families[p]]
            for p in labels}


def nested_amount_rows(clip_lengths: Iterable[int], fraction: float) -> np.ndarray:
    """Rows of one calibration run kept at a calibration amount: the first ceil(f L) rows of each
    clip of L retained rows. Returns a boolean mask over the run's retained rows."""
    mask = []
    for length in clip_lengths:
        keep = math.ceil(fraction * length)
        mask.extend([True] * keep + [False] * (length - keep))
    return np.asarray(mask, dtype=bool)


# ----------------------------------------------------------------------------- accuracy

def vertex_pearson(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson correlation over rows between predicted and measured response, one per vertex.

    Input: two (T, V) arrays. Output: (V,) correlations. A column with zero variance in either
    array scores 0, which is how a constant Spacetop vertex enters the mean.
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 2:
        raise ValueError(f"shapes {p.shape} and {t.shape} must match and be 2-D")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t))):
        raise ValueError("non-finite prediction or target")
    p = p - p.mean(axis=0)
    t = t - t.mean(axis=0)
    num = np.einsum("ij,ij->j", p, t)
    den = np.sqrt(np.einsum("ij,ij->j", p, p) * np.einsum("ij,ij->j", t, t))
    out = np.zeros(p.shape[1], dtype=np.float64)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out


def accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Accuracy of one run: the mean over vertices of the per-vertex Pearson correlation."""
    return float(vertex_pearson(pred, target).mean())


def accuracy_runs(pred: Mapping[str, np.ndarray], target: Mapping[str, np.ndarray],
                  runs: Iterable[str]) -> dict[str, float]:
    """Accuracy of each test run and their mean (``"mean"``), the score of every method."""
    runs = tuple(runs)
    out = {r: accuracy(pred[r], target[r]) for r in runs}
    out["mean"] = float(np.mean([out[r] for r in runs]))
    return out


# ----------------------------------------------------------------------------- ridge

def standardize_features(x: np.ndarray, calibration_rows: np.ndarray) -> np.ndarray:
    """Standardize each feature with its mean and standard deviation over the calibration rows."""
    x = np.asarray(x, dtype=np.float64)
    mu, sd = x[calibration_rows].mean(axis=0), x[calibration_rows].std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (x - mu) / sd


class RidgeBasis:
    """Ridge regression with one intercept per vertex, solved through the thin SVD of the design.

    For centered design X = U S V^T and centered target Y, the ridge coefficients at penalty a are
    W(a) = V diag(s / (s^2 + a)) U^T Y, so one SVD serves every penalty of the grid and every
    target fitted on the same rows. ``fit`` returns (U^T Y, mean of Y); ``predict`` maps a new
    design, projected onto V, to (X_new - mean X) W(a) + mean of Y.
    """

    def __init__(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.xm = x.mean(axis=0)
        u, s, vt = np.linalg.svd(x - self.xm, full_matrices=False)
        keep = s > s.max() * 1e-10
        self.u = np.ascontiguousarray(u[:, keep])
        self.s = s[keep]
        self.vt = np.ascontiguousarray(vt[keep])

    def fit(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        ym = y.mean(axis=0)
        return self.u.T @ (y - ym), ym

    def project(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.xm) @ self.vt.T

    def predict(self, projected: np.ndarray, fitted: tuple[np.ndarray, np.ndarray], alpha: float) -> np.ndarray:
        a, ym = fitted
        return (projected * (self.s / (self.s ** 2 + alpha))) @ a + ym

    def coefficients(self, fitted: tuple[np.ndarray, np.ndarray], alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """Explicit (weights, intercept) at one penalty, for folding the readout into a network."""
        a, ym = fitted
        w = self.vt.T @ ((self.s / (self.s ** 2 + alpha))[:, None] * a)
        return w, ym - self.xm @ w


def select_penalty(scores: Iterable[float], grid: tuple[float, ...] = GRID) -> tuple[float, bool]:
    """The penalty with the best score, ties to the smaller penalty, and whether it is at an edge."""
    scores = list(scores)
    idx = int(np.argmax(scores))     # argmax returns the first maximum: the smaller penalty
    return grid[idx], idx in (0, len(grid) - 1)


# ----------------------------------------------------------------------------- statistics

def bootstrap_ci(d: np.ndarray, seed: int, n_draws: int = N_DRAWS) -> list[float]:
    """95% percentile bootstrap interval of the mean, resampling units with replacement."""
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_draws, len(d)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def signflip_p(d: np.ndarray, seed: int, n_draws: int = N_DRAWS) -> float:
    """Two-sided sign-flip test of a zero mean; the smallest attainable p is 1 / (n_draws + 1)."""
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    null = (rng.choice((-1.0, 1.0), size=(n_draws, len(d))) * d).mean(axis=1)
    return float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n_draws + 1))


def summarize(d: np.ndarray, seed: int) -> dict:
    """Paired contrast over participants, each from a different family unit (the 30-person
    analyses): the family bootstrap then equals the participant bootstrap."""
    d = np.asarray(d, dtype=np.float64)
    return {"mean": float(d.mean()), "ci95_family_bootstrap": bootstrap_ci(d, seed),
            "p_two_sided_signflip": signflip_p(d, seed + 1), "n": int(d.size), "n_positive": int((d > 0).sum()),
            "quartiles": [float(q) for q in np.quantile(d, [0.25, 0.5, 0.75])]}


def _family_arrays(values, families) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    f = np.asarray(families, dtype=str)
    if v.ndim != 1 or v.shape != f.shape or v.size == 0 or not np.all(np.isfinite(v)):
        raise ValueError("values and families must be non-empty, finite 1-D arrays of equal length")
    uniq = np.unique(f)
    sums = np.array([v[f == fam].sum() for fam in uniq])
    counts = np.array([float((f == fam).sum()) for fam in uniq])
    return sums, counts, sums / counts


def family_equal_summary(values, families, seed: int, n_draws: int = N_DRAWS) -> dict:
    """Full-cohort HCP primary: average within each family unit, then equally across units.

    The interval resamples whole family units and the test flips the sign of each unit's mean.
    """
    v = np.asarray(values, dtype=np.float64)
    _, counts, fam = _family_arrays(v, families)
    obs = float(fam.mean())
    boot = fam[np.random.default_rng(seed).integers(0, len(fam), size=(n_draws, len(fam)))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    null = (np.random.default_rng(seed + 1).choice((-1.0, 1.0), size=(n_draws, len(fam))) * fam).mean(axis=1)
    return {"mean": obs, "ci95_family_bootstrap": [float(lo), float(hi)],
            "p_two_sided_family_signflip": float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_draws + 1)),
            "n_participants": int(counts.sum()), "n_families": len(fam),
            "n_positive_participants": int((v > 0).sum()), "n_positive_families": int((fam > 0).sum())}


def participant_equal_summary(values, families, seed: int, n_draws: int = N_DRAWS) -> dict:
    """Full-cohort sensitivity: participants weighted equally, family-cluster bootstrap of the ratio
    sum(values) / n, and sign flips of each unit's sum."""
    v = np.asarray(values, dtype=np.float64)
    sums, counts, fam = _family_arrays(v, families)
    obs = float(sums.sum() / counts.sum())
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_draws, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    null = (np.random.default_rng(seed + 1).choice((-1.0, 1.0), size=(n_draws, len(sums))) * sums).sum(axis=1) / counts.sum()
    return {"mean": obs, "ci95_family_bootstrap": [float(lo), float(hi)],
            "p_two_sided_family_signflip": float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_draws + 1)),
            "n_participants": int(counts.sum()), "n_families": len(sums),
            "n_positive_participants": int((v > 0).sum()), "n_positive_families": int((fam > 0).sum())}


def participant_bootstrap_summary(values, seed: int, n_draws: int = N_DRAWS) -> dict:
    """Spacetop: no pedigree is released, so participants are the resampling unit."""
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "ci95_participant_bootstrap": bootstrap_ci(v, seed, n_draws),
            "p_two_sided_signflip": signflip_p(v, seed + 1, n_draws), "n": int(v.size),
            "n_positive": int((v > 0).sum())}


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjustment of a family of p-values."""
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return [float(x) for x in adj]


def log_budget_weights(seconds: Iterable[int] = AMOUNTS) -> np.ndarray:
    """Normalized trapezoidal weights over ln(seconds). For 91, 356, 710 and 1,418 s they are
    0.248, 0.374, 0.252 and 0.126, so a difference curve's area is its weighted mean."""
    x = np.log(np.asarray(list(seconds), dtype=np.float64))
    if np.any(np.diff(x) <= 0):
        raise ValueError("seconds must be strictly increasing")
    dx = np.diff(x)
    w = np.zeros(len(x))
    w[:-1] += dx / 2
    w[1:] += dx / 2
    return w / (x[-1] - x[0])


def log_budget_area(curve: np.ndarray, seconds: Iterable[int] = AMOUNTS) -> np.ndarray:
    """(n_participants, n_amounts) difference curves to their normalized log-budget areas."""
    return np.asarray(curve, dtype=np.float64) @ log_budget_weights(seconds)
