"""Fine-tuning from ridge personalization: LP-FT and the fine-tuning confirmation with LoRA.

This module implements the Methods paragraphs "Ridge personalization + LP-FT" and "Fine-tuning
confirmation". Both start from the released TRIBE v2 encoder after the frozen feature extractors
(modality projectors, transformer and the final 1,152-to-2,048 linear layer) and replace the released
average-subject readout with one affine readout of the pooled 2,048-d hidden state on the 18,954
valid vertices. That readout is set exactly to ridge personalization (shared readout plus personal
ridge correction, with the feature standardization folded in), so the model before any update
reproduces ridge personalization.

LP-FT trains the encoder and the readout together and selects the number of steps (0 to 32) and the
learning rate by nested validation across the two calibration runs. The confirmation compares 12
recipes (full encoder, or rank-8 or rank-32 adapters on the attention projections) in HCP, then tests
the selected recipe in Spacetop with nested session-level step selection from 0 to 512 steps.

The model comes from the released ``tribev2`` package and the ``facebook/tribev2`` checkpoint,
loaded by ``methods.joint_finetuning.load_released``. The code relies on the model attributes
``projectors``, ``transformer_forward``, ``low_rank_head`` (the released 1,152-to-2,048 layer),
``encoder`` (the x-transformers encoder whose attention layers hold ``to_q``, ``to_k``, ``to_v`` and
``to_out``), ``pooler`` and ``predictor``, which is deleted. Readout arithmetic, batch streams,
layouts and every selection rule are pure NumPy and import without torch.
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Mapping, Sequence

import numpy as np

from methods.common import GRID, LAG, N_VALID, RidgeBasis, accuracy, select_penalty, vertex_pearson
from methods.joint_finetuning import MODALITIES, encode_backbone, load_released, stream

# ----------------------------------------------------------------------------- settings

#: Width of the pooled hidden state, the input of the affine readout.
H_DIM = 2048
#: The affine readout: 2,048 weights and one intercept per valid vertex.
READOUT_PARAMETERS = (H_DIM + 1) * N_VALID                     # 38,836,746
#: Encoder after the frozen extractors: projectors, transformer and the final linear layer.
ENCODER_PARAMETERS = 135_233_681
#: Seconds per window, 200 samples at 2 Hz pooled to 100 rows.
WINDOW = 100
WINDOWS_PER_RUN = 8

#: At most four windows per optimizer step.
MAX_WINDOWS = 4
#: Linear warm-up of both learning rates over the first four steps, then a constant rate.
WARMUP_STEPS = 4
#: The readout learns at one tenth of the encoder (or adapter) rate.
READOUT_RATE = 0.1
#: AdamW settings, with weight decay on every trained parameter and no gradient clipping.
BETAS, EPS, WEIGHT_DECAY = (0.9, 0.999), 1e-8, 0.01
#: Refit seeds, and the seed of every selection trajectory.
SEEDS = (33, 34, 35)
SELECTION_SEED = 33
#: Candidates within this band of the best validation accuracy count as tied.
TIE_BAND = 1e-6
INNER_FOLDS = ("inner1", "inner2")
REFIT = "refit"

#: LP-FT: checkpoints and encoder learning rates.
LPFT_CHECKPOINTS = (0, 1, 2, 4, 8, 16, 32)
LPFT_STEPS = 32
LPFT_RATES = (1e-6, 1e-5)

#: Fine-tuning confirmation: checkpoints, arms and the 12 recipes.
CHECKPOINTS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAX_STEPS = 512
FULL_RATES = (1e-6, 1e-5, 3e-5, 1e-4)
LORA_RATES = (1e-5, 1e-4, 1e-3, 3e-3)
ARMS = ("full", "lora8", "lora32")
HEAD_ONLY = "head"
LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out")
N_LORA_MATRICES = 32                                            # 8 attention layers x 4 projections
LORA_SHAPE = (1152, 1152)
#: Labeled calibration seconds of the HCP development and of the two Spacetop amounts.
HCP_DEVELOPMENT_SECONDS = 1418
SPACETOP_AMOUNTS = ("2907", "1418")


def arm_rank(arm: str) -> int | None:
    return int(arm[4:]) if arm.startswith("lora") else None


def recipe_id(arm: str, rate: float) -> str:
    return f"{arm}@{rate:.0e}"


RECIPES = tuple([{"id": recipe_id("full", r), "arm": "full", "rank": None, "rate": r} for r in FULL_RATES]
                + [{"id": recipe_id(a, r), "arm": a, "rank": arm_rank(a), "rate": r}
                   for a in ("lora8", "lora32") for r in LORA_RATES])
RECIPE = {r["id"]: r for r in RECIPES}


def lora_parameters(rank: int) -> int:
    """Adapter parameters at a rank: A (r x 1152) and B (1152 x r) on each of the 32 matrices."""
    return N_LORA_MATRICES * rank * (LORA_SHAPE[0] + LORA_SHAPE[1])


# ----------------------------------------------------------------------------- batches and rates

def lpft_key(label: str, seconds: int, fold: str) -> str:
    """Batch-stream key of an LP-FT trajectory. The learning rate is not part of it."""
    return f"{label}|{seconds}|{fold}"


def confirmation_key(cohort: str, label: str, amount, fold: str) -> str:
    """Batch-stream key of a confirmation trajectory. The rate and the arm are not part of it, so a
    trained arm and the readout-only control see the same batches."""
    return f"{cohort}|{label}|{amount}|{fold}"


def lora_key(key: str) -> str:
    """The LoRA A matrices draw from their own stream, keyed "lora|" + the batch key."""
    return "lora|" + key


def batches(train_windows: Sequence[int], seed: int, key: str, steps: int) -> list[tuple[int, ...]]:
    """Window groups of each step.

    Each pass draws one permutation of the training windows and splits it into K = ceil(n / 4)
    groups with ``numpy.array_split`` (sizes differ by at most one, larger groups first). Every
    group is kept, and a trajectory stops after its last step even in the middle of a pass.
    """
    rng = stream(seed, key)
    tw = np.asarray(train_windows, dtype=np.int64)
    k = math.ceil(len(tw) / MAX_WINDOWS)
    out: list[tuple[int, ...]] = []
    while len(out) < steps:
        perm = rng.permutation(tw)
        out.extend(tuple(int(x) for x in g) for g in np.array_split(perm, k))
    return out[:steps]


def forward_split(windows: Sequence[int]) -> list[tuple[int, ...]]:
    """Forward-only passes: windows in order, ceil(n / 4) groups of sizes differing by at most one."""
    w = np.asarray(sorted(windows), dtype=np.int64)
    return [tuple(int(x) for x in g) for g in np.array_split(w, math.ceil(len(w) / MAX_WINDOWS))]


def warmup(t: int) -> float:
    """Multiplier of both learning rates at update t = 1, 2, ...: min(t / 4, 1)."""
    if t < 1:
        raise ValueError("updates count from 1")
    return min(t / WARMUP_STEPS, 1.0)


# ----------------------------------------------------------------------------- rows and windows

def hcp_window_index(run_position: int, response_trs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Window id and position of each response TR of an HCP run.

    Windows are numbered run by run (eight per run, in the order MOVIE1 to MOVIE4), so run k's
    window w has id 8 k + w. Response TR t pairs with stimulus second t - LAG.
    """
    w, k = np.divmod(np.asarray(response_trs, dtype=np.int64) - LAG, WINDOW)
    return run_position * WINDOWS_PER_RUN + w, k


def rows_to_windows(values: np.ndarray, gid: np.ndarray, pos: np.ndarray, n_windows: int) -> np.ndarray:
    """(n_windows, 100, F) float32 holding row i of ``values`` at (gid[i], pos[i]), zero elsewhere."""
    v = np.asarray(values)
    out = np.zeros((n_windows, WINDOW, v.shape[1]), dtype=np.float32)
    out[np.asarray(gid), np.asarray(pos)] = v
    return out


def trajectory_layout(train_gid: np.ndarray, train_pos: np.ndarray, n_windows: int) -> dict:
    """Training windows, K and the loss mask of one trajectory.

    Only windows holding at least one labeled row train. The encoder sees each of them whole,
    including stimulus seconds outside the amount, and the mask keeps the labeled rows only.
    """
    mask = np.zeros((n_windows, WINDOW), dtype=bool)
    mask[np.asarray(train_gid), np.asarray(train_pos)] = True
    windows = sorted(set(int(g) for g in np.asarray(train_gid)))
    return {"windows": windows, "K": math.ceil(len(windows) / MAX_WINDOWS), "n_train": int(mask.sum()),
            "mask": mask}


def validation_set(gid: np.ndarray, pos: np.ndarray, run_of_row: np.ndarray, y_rows: np.ndarray) -> dict:
    """Validation rows: window ids and positions, the run of each row and the measured response."""
    return {"windows": sorted(set(int(g) for g in np.asarray(gid))), "gid": np.asarray(gid),
            "pos": np.asarray(pos), "run": np.asarray(run_of_row), "y": np.asarray(y_rows, dtype=np.float64)}


# ----------------------------------------------------------------------------- ridge readouts

def standardization(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each feature over the rows, a deviation below 1e-8 set to 1.

    The rows are stimulus features only, so no response enters the standardization.
    """
    x = np.asarray(x, dtype=np.float64)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def ridge_parts(x_std: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    """Ridge with one intercept per vertex on standardized features, kept as its pieces.

    The prediction is (x - x_mean) B + y_mean, as ``RidgeBasis.predict`` returns it.
    """
    basis = RidgeBasis(x_std)
    fitted = basis.fit(y)
    w, _ = basis.coefficients(fitted, alpha)
    return {"B": w, "x_mean": basis.xm, "y_mean": fitted[1], "alpha": float(alpha)}


def predict_parts(parts: dict, x_std: np.ndarray) -> np.ndarray:
    return (np.asarray(x_std, dtype=np.float64) - parts["x_mean"]) @ parts["B"] + parts["y_mean"]


def shared_readout(x_std: np.ndarray, g: np.ndarray, train: np.ndarray, val_by_run: Mapping[str, np.ndarray],
                   alpha: float | None = None) -> dict:
    """The shared readout: ridge to the group response on the training-clip rows, not refitted.

    Without a given penalty, the penalty is the one whose prediction of the validation clips scores
    best, as the mean over runs of each run's mean per-vertex correlation, ties to the smaller penalty.
    """
    x_std = np.asarray(x_std, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    basis = RidgeBasis(x_std[train])
    fitted = basis.fit(g[train])
    if alpha is None:
        proj = {r: basis.project(x_std[m]) for r, m in val_by_run.items()}
        scores = [float(np.mean([accuracy(basis.predict(proj[r], fitted, a), g[m]) for r, m in val_by_run.items()]))
                  for a in GRID]
        alpha, _ = select_penalty(scores)
    w, _ = basis.coefficients(fitted, alpha)
    return {"B": w, "x_mean": basis.xm, "y_mean": fitted[1], "alpha": float(alpha)}


def personal_correction(x_std: np.ndarray, y: np.ndarray, shared: dict, alpha: float) -> dict:
    """The personal ridge correction: ridge of the residual y - shared(x) at one penalty."""
    return ridge_parts(x_std, np.asarray(y, dtype=np.float64) - predict_parts(shared, x_std), alpha)


def leave_one_clip_out_penalty(x_std: np.ndarray, y: np.ndarray, s: np.ndarray, clips: np.ndarray) -> dict:
    """Penalty of an inner-fold correction, chosen inside its training run or session.

    Each clip in turn is left out, the correction is fitted on the other clips, and the out-of-clip
    predictions (shared prediction plus correction) are pooled over clips. The pooled prediction is
    scored by the mean over vertices of the per-vertex correlation, and the first maximum wins, so
    ties go to the smaller penalty.
    """
    x_std, y, s = (np.asarray(a, dtype=np.float64) for a in (x_std, y, s))
    if not (np.all(np.isfinite(x_std)) and np.all(np.isfinite(y)) and np.all(np.isfinite(s))):
        raise ValueError("a non-finite input of the nested penalty selection")
    fits = []
    for c in dict.fromkeys(np.asarray(clips).tolist()):
        out = np.asarray(clips) == c
        basis = RidgeBasis(x_std[~out])
        fitted = basis.fit((y - s)[~out])
        fits.append((out, basis, basis.project(x_std[out]), fitted))
    scores = []
    for alpha in GRID:
        pooled = np.empty_like(y)
        for out, basis, proj, fitted in fits:
            pooled[out] = basis.predict(proj, fitted, alpha) + s[out]
        scores.append(float(vertex_pearson(pooled, y).mean()))
    alpha, at_edge = select_penalty(scores)
    return {"alpha": float(alpha), "at_edge": bool(at_edge), "scores": scores}


def fold_readout(parts: Sequence[dict], mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold ridge pieces fitted on standardized features into one affine map of the raw features.

    With B = sum of the pieces' weights and c = sum of y_mean - x_mean B, the summed prediction on
    standardized features (h - mu) / sd equals h W + b with W = diag(1 / sd) B and b = c - (mu / sd) B.
    """
    B = sum(p["B"] for p in parts)
    c = sum(p["y_mean"] - p["x_mean"] @ p["B"] for p in parts)
    return np.ascontiguousarray(B / sd[:, None]), c - (mu / sd) @ B


def relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    """max |a - b| / max |b|, the measure behind the step-0 check (at most 1e-6)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def _split_runs(runs: Sequence[str]) -> dict:
    return {"inner1": (runs[0], runs[1]), "inner2": (runs[1], runs[0])}


def lpft_readouts(h: Mapping[str, np.ndarray], y: Mapping[str, np.ndarray], g: Mapping[str, np.ndarray],
                  amount: Mapping[str, np.ndarray], clips: Mapping[str, np.ndarray],
                  validation_clips: Mapping[str, np.ndarray], shared_alpha: float, full_alpha: float,
                  runs: Sequence[str] = ("MOVIE1", "MOVIE2")) -> dict:
    """The three starting readouts of one LP-FT participant and amount, folded on raw features.

    Inputs per calibration run, at the run's retained rows: ``h`` the raw 2,048-d representation,
    ``y`` the participant's response, ``g`` the group response of the participant's population,
    ``amount`` the rows kept at the amount (``common.nested_amount_rows``), ``clips`` the clip label
    of each row and ``validation_clips`` the rows of the run's second clip.

    The features are standardized over all 1,418 calibration rows, at every amount. The shared
    readout is fitted on the training clips of both runs at its recorded penalty (10^5 in every
    fold), and all three readouts use it. ``full`` adds the correction fitted on the amount's rows
    of both runs at ridge personalization's penalty for that amount (chosen by leaving one run out).
    ``inner1`` and ``inner2`` add a correction fitted on the amount's rows of one run alone, with
    its penalty chosen by leaving one clip of that run out.
    """
    mu, sd = standardization(np.concatenate([h[r] for r in runs]))
    x = {r: (np.asarray(h[r], dtype=np.float64) - mu) / sd for r in runs}
    tr = {r: ~np.asarray(validation_clips[r], dtype=bool) for r in runs}
    shared = ridge_parts(np.concatenate([x[r][tr[r]] for r in runs]),
                         np.concatenate([np.asarray(g[r], dtype=np.float64)[tr[r]] for r in runs]), shared_alpha)
    out = {"penalties": {"shared": float(shared_alpha), "full": float(full_alpha)}}
    xa = np.concatenate([x[r][amount[r]] for r in runs])
    ya = np.concatenate([np.asarray(y[r], dtype=np.float64)[amount[r]] for r in runs])
    out["full"] = fold_readout([shared, personal_correction(xa, ya, shared, full_alpha)], mu, sd)
    for fold, (a, _) in _split_runs(runs).items():
        xr, yr = x[a][amount[a]], np.asarray(y[a], dtype=np.float64)[amount[a]]
        sel = leave_one_clip_out_penalty(xr, yr, predict_parts(shared, xr), np.asarray(clips[a])[amount[a]])
        out[fold] = fold_readout([shared, personal_correction(xr, yr, shared, sel["alpha"])], mu, sd)
        out["penalties"][fold] = sel["alpha"]
    return out


def confirmation_hcp_readouts(h: Mapping[str, np.ndarray], y: Mapping[str, np.ndarray],
                              g: Mapping[str, np.ndarray], clips: Mapping[str, np.ndarray],
                              validation_clips: Mapping[str, np.ndarray],
                              runs: Sequence[str] = ("MOVIE1", "MOVIE2")) -> dict:
    """The inner starting readouts of the HCP development, rebuilt from the training run alone.

    Inputs as ``lpft_readouts`` at 1,418 s, where every retained row is labeled. For the inner fold
    that trains on run a, the features are standardized over run a's rows, the shared readout is
    fitted to the group response on run a's training clips with its penalty chosen on run a's
    validation clip, and the correction is fitted on all of run a with its penalty chosen by leaving
    one clip of run a out. Nothing from the validation run enters the readout.
    """
    out = {"penalties": {}}
    for fold, (a, _) in _split_runs(runs).items():
        mu, sd = standardization(h[a])
        x = (np.asarray(h[a], dtype=np.float64) - mu) / sd
        val = np.asarray(validation_clips[a], dtype=bool)
        shared = shared_readout(x, g[a], ~val, {a: val})
        yr = np.asarray(y[a], dtype=np.float64)
        sel = leave_one_clip_out_penalty(x, yr, predict_parts(shared, x), np.asarray(clips[a]))
        out[fold] = fold_readout([shared, personal_correction(x, yr, shared, sel["alpha"])], mu, sd)
        out["penalties"][fold] = {"shared": shared["alpha"], "correction": sel["alpha"]}
    return out


def spacetop_shared_readouts(h: np.ndarray, g: np.ndarray, session: np.ndarray, run: np.ndarray,
                             validation_clips: np.ndarray, sessions: Sequence[str] = ("ses-01", "ses-02")) -> dict:
    """The shared readouts of one Spacetop outer fold. They do not depend on the amount.

    Inputs over the 2,907 calibration rows: raw representation ``h``, the fold's group response
    ``g``, and the session, run and validation-clip label of each row. ``final`` is standardized
    over all calibration rows and fitted on the 1,611 training-clip rows, with its penalty chosen on
    the second clip of each calibration run. ``inner1`` and ``inner2`` repeat this inside one
    calibration session, standardized over that session's rows.
    """
    session, run = np.asarray(session), np.asarray(run)
    val = np.asarray(validation_clips, dtype=bool)

    def fit(rows):
        mu, sd = standardization(h[rows])
        x = (np.asarray(h[rows], dtype=np.float64) - mu) / sd
        r, v = run[rows], val[rows]
        by_run = {k: v & (r == k) for k in dict.fromkeys(r.tolist())}
        return {"parts": shared_readout(x, np.asarray(g, dtype=np.float64)[rows], ~v, by_run), "mu": mu, "sd": sd,
                "rows": rows}

    out = {"final": fit(np.arange(len(session)))}
    for fold, ses in zip(INNER_FOLDS, sessions):
        out[fold] = fit(np.flatnonzero(session == ses))
    return out


def spacetop_readouts(h: np.ndarray, y: np.ndarray, shared: dict, session: np.ndarray, clips: np.ndarray,
                      selected: np.ndarray, final_alpha: float, sessions: Sequence[str] = ("ses-01", "ses-02")) -> dict:
    """The three starting readouts of one Spacetop participant and amount.

    ``selected`` marks the amount's labeled calibration rows. ``final`` adds to the final shared
    readout the correction fitted on all selected rows at ridge personalization's penalty (chosen by
    holding out one session), and it is the readout that the refits start from. The inner readouts
    add to their session's shared readout a correction fitted on the selected rows of that session,
    with its penalty chosen by leaving one clip out.
    """
    y = np.asarray(y, dtype=np.float64)
    sel = np.asarray(selected, dtype=bool)
    out = {"penalties": {"final": float(final_alpha)}}
    f = shared["final"]
    x = (np.asarray(h, dtype=np.float64) - f["mu"]) / f["sd"]
    out["final"] = fold_readout([f["parts"], personal_correction(x[sel], y[sel], f["parts"], final_alpha)],
                                f["mu"], f["sd"])
    for fold, ses in zip(INNER_FOLDS, sessions):
        s = shared[fold]
        rows = np.flatnonzero((np.asarray(session) == ses) & sel)
        xr = (np.asarray(h[rows], dtype=np.float64) - s["mu"]) / s["sd"]
        pick = leave_one_clip_out_penalty(xr, y[rows], predict_parts(s["parts"], xr), np.asarray(clips)[rows])
        out[fold] = fold_readout([s["parts"], personal_correction(xr, y[rows], s["parts"], pick["alpha"])],
                                 s["mu"], s["sd"])
        out["penalties"][fold] = pick["alpha"]
    return out


# ----------------------------------------------------------------------------- selection rules

def lpft_candidates() -> list[tuple[int, float | None]]:
    """LP-FT's 13 candidates in tie order: step 0, then each step from 1 to 32 at 1e-6 before 1e-5."""
    return [(0, None)] + [(t, eta) for t in LPFT_CHECKPOINTS[1:] for eta in LPFT_RATES]


def eligible_scores(losses: Sequence[float], scores: Mapping[int, float]) -> dict[int, float]:
    """A non-finite training loss or validation score makes that checkpoint and every later one
    ineligible (score minus infinity). Step 0 does not depend on any loss."""
    out, broken = {}, False
    for t in sorted(scores):
        if t > 0 and not all(np.isfinite(losses[:t])):
            broken = True
        if not np.isfinite(scores[t]):
            broken = True
        out[t] = -math.inf if broken else float(scores[t])
    return out


def lpft_candidate_scores(fold_scores: Mapping[str, dict]) -> dict[tuple, float]:
    """Mean over the two inner folds of each candidate's validation accuracy.

    ``fold_scores[fold]`` holds "step0" and, for each rate, {step: accuracy}.
    """
    out = {(0, None): float(np.mean([fold_scores[f]["step0"] for f in fold_scores]))}
    for t in LPFT_CHECKPOINTS[1:]:
        for eta in LPFT_RATES:
            vals = [fold_scores[f][eta][t] for f in fold_scores]
            out[(t, eta)] = -math.inf if any(v == -math.inf for v in vals) else float(np.mean(vals))
    return out


def select_lpft(scores: Mapping[tuple, float], band: float = TIE_BAND) -> dict:
    """The first candidate, in tie order, within 1e-6 of the best mean validation accuracy."""
    order = lpft_candidates()
    best = max(scores[c] for c in order)
    for i, c in enumerate(order):
        if scores[c] >= best - band:
            return {"step": c[0], "eta": c[1], "index": i, "score": scores[c], "max": best}
    raise RuntimeError("no candidate selected")


def mean_curve(curves: Mapping[str, Mapping]) -> dict[int, float]:
    """{fold: {step: accuracy}} to {step: mean over the two inner folds}."""
    if sorted(curves) != sorted(INNER_FOLDS):
        raise ValueError(f"inner folds {sorted(curves)}")
    out = {}
    for t in CHECKPOINTS:
        vals = [float(curves[f][t] if t in curves[f] else curves[f][str(t)]) for f in sorted(curves)]
        out[t] = float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float("nan")
    return out


def select_step(curve: Mapping[int, float], allowed: Sequence[int] = CHECKPOINTS, band: float = TIE_BAND) -> int:
    """The fewest steps whose value lies within 1e-6 of the best over the allowed checkpoints."""
    vals = [float(curve[t]) for t in allowed]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("a non-finite validation value")
    best = max(vals)
    return next(t for t, v in zip(allowed, vals) if v >= best - band)


def policies(curves: Mapping[str, Mapping]) -> dict:
    """The Spacetop step policies of one participant and amount.

    ``t_star`` is selected over 0 to 512 steps (0 keeps ridge personalization). ``t_plus``, the best
    positive step, is selected over 1 to 512 and equals t_star when t_star is positive, so the two
    policies share their refit. ``refit_step`` is the step the trained arm is refitted at.
    """
    c = mean_curve(curves)
    t_star = select_step(c, CHECKPOINTS)
    t_plus = t_star if t_star > 0 else select_step(c, CHECKPOINTS[1:])
    return {"t_star": t_star, "t_plus": t_plus, "refit_step": t_star if t_star > 0 else t_plus, "mean_curve": c}


def recipe_score(curves_by_participant: Mapping[str, Mapping]) -> dict:
    """A development recipe's score: the mean over participants of the best mean validation accuracy
    over the two inner folds at a common positive step. Step 0 is left out so the score ranks
    recipes that update the model. A non-finite curve gives a non-finite score."""
    best = []
    for lab in sorted(curves_by_participant):
        c = mean_curve(curves_by_participant[lab])
        vals = [c[t] for t in CHECKPOINTS]
        if not all(math.isfinite(v) for v in vals):
            return {"score": float("nan"), "finite": False, "n": len(curves_by_participant)}
        best.append(max(c[t] for t in CHECKPOINTS[1:]))
    return {"score": float(np.mean(best)), "finite": True, "n": len(best)}


def tie_order(rid: str) -> tuple:
    """Order among tied recipes: smaller rate, then adapters before the full encoder, then smaller rank."""
    r = RECIPE[rid]
    return (r["rate"], 0 if r["arm"].startswith("lora") else 1, r["rank"] or 0)


def choose_recipe(scores: Mapping[str, float], eligible: Sequence[str]) -> dict:
    """The selected recipe among eligible ones, the tie rule applied once within 1e-6 of the best.

    A recipe is ineligible if any of its development trajectories had a non-finite loss, gradient
    or prediction.
    """
    cand = {k: float(v) for k, v in scores.items() if k in set(eligible) and math.isfinite(float(v))}
    if not cand:
        return {"winner": None}
    best = max(cand.values())
    ties = sorted((k for k, v in cand.items() if v >= best - TIE_BAND), key=tie_order)
    return {"winner": ties[0], "max": best, "tied": ties, "score": cand[ties[0]]}


def policy_predictions(pol: Mapping, refits: Mapping[tuple, np.ndarray], ridge_prediction: np.ndarray, arm: str) -> dict:
    """Test predictions of the three Spacetop policies, one per seed.

    A policy that selects step 0 returns the ridge personalization prediction. Otherwise it returns
    the refits ``refits[(arm, seed)]`` and ``refits[("head", seed)]``.
    """
    def take(a, step):
        return [ridge_prediction] if step == 0 else [refits[(a, s)] for s in SEEDS]

    return {"selected_step": take(arm, pol["t_star"]), "best_positive_step": take(arm, pol["t_plus"]),
            "readout_only": take(HEAD_ONLY, pol["t_star_head"])}


# ----------------------------------------------------------------------------- model (torch)

def deterministic() -> None:
    """Deterministic GPU algorithms, a fixed cuBLAS workspace, no TF32 and full float32 precision."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def build_released_model(checkpoint_dir, verify: bool = True):
    """The released model in unseen-subject mode, the starting encoder of every arm."""
    from neuraltrain.models import BaseModelConfig

    released, ckpt = load_released(checkpoint_dir, verify)
    cfg = BaseModelConfig.model_validate(dict(released["brain_model_config"]))
    cfg.subject_layers.n_subjects = 0
    cfg.subject_layers.average_subjects = True
    model = cfg.build(**ckpt["model_build_args"])
    model.load_state_dict({k.removeprefix("model."): v.clone() for k, v in ckpt["state_dict"].items()}, strict=True)
    return model.eval()


def pool_pairs(x):
    """(B, 200, F) at 2 Hz to (B, 100, F), the mean of each pair of samples.

    The released pooler is AdaptiveAvgPool1d(100) on 200 samples, whose windows are exactly the pairs
    [2i, 2i + 2). Its CUDA backward is not deterministic, so training uses this equivalent mean.
    """
    return x.unflatten(1, (x.shape[1] // 2, 2)).mean(dim=2)


def find_lora_targets(model) -> list:
    """Every bias-free linear layer named to_q, to_k, to_v or to_out under ``model.encoder``."""
    import torch

    out = []
    for name, mod in model.encoder.named_modules():
        if name.rsplit(".", 1)[-1] in LORA_TARGETS and isinstance(mod, torch.nn.Linear):
            if mod.bias is not None:
                raise RuntimeError(f"adapter target encoder.{name} has a bias")
            out.append((f"encoder.{name}", mod))
    return sorted(out, key=lambda kv: kv[0])


class LoRA:
    """Low-rank adapters of rank r on the 32 attention projections, added by forward hooks.

    Each target's output gains (alpha / r) B A x with alpha = r. A is uniform in plus or minus
    1 / sqrt(fan_in), the bound of ``kaiming_uniform_(a=sqrt(5))``, and B is zero, so the first
    forward equals the frozen model exactly. A is drawn in float64 by NumPy from the stream
    rng([seed, crc32("lora|" + key)]) in sorted target order and cast to float32, so it is the same
    on every device. The base weights stay frozen and never enter the optimizer.
    """

    def __init__(self, model, rank: int, device):
        import torch

        self.rank = int(rank)
        self.scale = 1.0                                          # alpha / r with alpha = r
        self.targets = find_lora_targets(model)
        if len(self.targets) != N_LORA_MATRICES:
            raise RuntimeError(f"{len(self.targets)} adapter targets, expected {N_LORA_MATRICES}")
        dev = torch.device(device)
        self.A = [torch.nn.Parameter(torch.zeros(self.rank, m.in_features, dtype=torch.float32, device=dev))
                  for _, m in self.targets]
        self.B = [torch.nn.Parameter(torch.zeros(m.out_features, self.rank, dtype=torch.float32, device=dev))
                  for _, m in self.targets]
        for p in (*self.A, *self.B):
            p.requires_grad_(False)                               # a trajectory switches them on
        self.enabled = False
        self.handles = [m.register_forward_hook(self._hook(i)) for i, (_, m) in enumerate(self.targets)]

    def _hook(self, i: int):
        import torch.nn.functional as F

        def hook(_module, inputs, output):
            if not self.enabled:
                return output
            delta = F.linear(F.linear(inputs[0], self.A[i]), self.B[i])
            return output + (delta if self.scale == 1.0 else self.scale * delta)
        return hook

    def reset(self, seed: int, key: str) -> None:
        import torch

        rng = stream(seed, lora_key(key))
        with torch.no_grad():
            for (_, m), A, B in zip(self.targets, self.A, self.B):
                bound = 1.0 / math.sqrt(m.in_features)
                A.copy_(torch.as_tensor(rng.uniform(-bound, bound, size=(self.rank, m.in_features)).astype(np.float32)))
                B.zero_()
                A.grad = B.grad = None

    def named(self) -> list:
        out = []
        for (name, _), A, B in zip(self.targets, self.A, self.B):
            out += [(f"{name}.lora_A", A), (f"{name}.lora_B", B)]
        return out


class EncoderReadout:
    """The released encoder after the frozen extractors and one float64 affine readout.

    The model stays in eval mode, so no dropout is active. The encoder runs in float32 and its pooled
    output is cast to float64 before the readout h W + b. ``arm`` picks the trained parameters:

        full     every encoder parameter (135,233,681) and the readout
        lora8    rank-8 adapters and the readout, the encoder frozen
        lora32   rank-32 adapters and the readout, the encoder frozen
        head     the readout alone. The frozen encoder's pooled output is computed once per window.

    ``features[m]`` is (n_windows, L, D, 200), the cached extractor output of modality m.
    ``patterns[w]`` drops modalities of window w with the bit convention of
    ``joint_finetuning.MODALITIES``. In Spacetop the text bit is set for clips without words, whose
    text features are zero, so the text block is zero after its projector.
    """

    def __init__(self, model, features: Mapping, device, patterns: Sequence[int] | None = None):
        import torch

        self.device = torch.device(device)
        if hasattr(model, "predictor"):
            del model.predictor                                    # the released readout is replaced
        if hasattr(model, "temporal_smoothing") or getattr(model.config, "linear_baseline", False):
            raise RuntimeError("the model has a stage outside transformer_forward")
        pooler = model.pooler
        if not (isinstance(pooler, torch.nn.AdaptiveAvgPool1d) and pooler.output_size in (100, (100,))):
            raise RuntimeError("the pooler is not AdaptiveAvgPool1d(100)")
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.features = {m: features[m].to(self.device) for m in MODALITIES}
        n = int(next(iter(self.features.values())).shape[0])
        self.patterns = [int(x) for x in (patterns if patterns is not None else [0] * n)]
        self.released = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.W = torch.nn.Parameter(torch.zeros(H_DIM, 1, dtype=torch.float64, device=self.device))
        self.b = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64, device=self.device))
        self.loras: dict[int, LoRA] = {}
        self.arm = "full"
        self.cache = None

    def set_arm(self, arm: str) -> None:
        if arm not in (*ARMS, HEAD_ONLY):
            raise ValueError(arm)
        for lo in self.loras.values():
            lo.enabled = False
        r = arm_rank(arm)
        if r is not None:
            if r not in self.loras:
                self.loras[r] = LoRA(self.model, r, self.device)
            self.loras[r].enabled = True
        self.arm = arm

    @property
    def lora(self) -> LoRA | None:
        r = arm_rank(self.arm)
        return self.loras[r] if r is not None else None

    def encoder_named(self) -> list:
        """The trained parameters besides the readout: all encoder weights, the adapters, or none."""
        if self.arm == "full":
            return list(self.model.named_parameters())
        return self.lora.named() if self.lora is not None else []

    def optimizer(self, eta: float):
        """AdamW with two groups: encoder or adapters at eta, readout at 0.1 eta, decay 0.01 on both."""
        import torch

        enc = [p for _, p in self.encoder_named()]
        return torch.optim.AdamW([{"params": enc, "lr": eta}, {"params": [self.W, self.b], "lr": READOUT_RATE * eta}],
                                 betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY, amsgrad=False)

    def reset(self, W: np.ndarray, b: np.ndarray, seed: int | None = None, key: str | None = None) -> None:
        """Released encoder weights, the given readout and, for an adapter arm, fresh adapters."""
        import torch

        self.model.load_state_dict(self.released, strict=True)
        self.W = torch.nn.Parameter(torch.tensor(W, dtype=torch.float64, device=self.device))
        self.b = torch.nn.Parameter(torch.tensor(b, dtype=torch.float64, device=self.device))
        for _, p in self.model.named_parameters():
            p.grad = None
        if self.lora is not None:
            if seed is None or key is None:
                raise ValueError("an adapter reset needs its seed and key")
            self.lora.reset(seed, key)

    def encode(self, windows: Sequence[int]):
        """Pooled hidden state (B, 100, 2048) in float32."""
        if self.arm == HEAD_ONLY:
            import torch

            if self.cache is None:
                raise RuntimeError("the readout-only arm needs the frozen encoder cache")
            return torch.stack([self.cache[int(w)] for w in windows])
        z = encode_backbone(self.model, self.features, list(windows), [self.patterns[int(w)] for w in windows],
                            self.device)
        return pool_pairs(self.model.low_rank_head(z))

    def forward(self, windows: Sequence[int]):
        """Prediction (B, 100, V) in float64."""
        import torch

        return self.encode(windows).to(torch.float64) @ self.W + self.b

    def build_cache(self, windows: Sequence[int]) -> None:
        """The released encoder's pooled output of every window, for the readout-only arm."""
        import torch

        arm = self.arm
        self.set_arm("full")
        self.model.load_state_dict(self.released, strict=True)
        cache = {}
        with torch.no_grad():
            for wb in forward_split(windows):
                y = pool_pairs(self.model.low_rank_head(encode_backbone(
                    self.model, self.features, list(wb), [self.patterns[w] for w in wb], self.device)))
                for j, w in enumerate(wb):
                    cache[int(w)] = y[j].clone()
        self.cache = cache
        self.set_arm(arm)


def encoder_parameter_count(model) -> int:
    """Parameters of the released model outside its readout, 135,233,681 for the released checkpoint."""
    return int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith("predictor.")))


# ----------------------------------------------------------------------------- loss, scores, trajectory

def batch_loss(pred, target, mask, k: int, n_train: int):
    """Row-weighted mean squared error over the labeled rows and the valid vertices.

    The loss of one step is K x (sum of squared errors over the batch's labeled rows) / (N_train x V).
    Over the K steps of a pass this averages to the mean squared error of every labeled row once.
    ``where`` makes rows outside the mask contribute exactly zero to the loss and to every gradient.
    """
    import torch

    d = torch.where(mask[..., None], pred - target, torch.zeros((), dtype=pred.dtype, device=pred.device))
    return k * (d * d).sum() / (n_train * pred.shape[-1])


def pearson_mean(pred, target) -> float:
    """Mean over vertices of the per-vertex correlation, in float64. A zero-variance column scores 0."""
    import torch

    p = pred.double() - pred.double().mean(0)
    t = target.double() - target.double().mean(0)
    num = (p * t).sum(0)
    den = torch.sqrt((p * p).sum(0) * (t * t).sum(0))
    ok = den > 1e-12
    r = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))
    return float(r.mean())


def forward_batches(net: EncoderReadout, windows: Sequence[int]) -> dict:
    """Forward-only passes in ``forward_split`` order: {window id: (100, V)}."""
    import torch

    out = {}
    with torch.no_grad():
        for wb in forward_split(windows):
            y = net.forward(wb)
            for j, w in enumerate(wb):
                out[w] = y[j]
    return out


def gather_rows(per_window: Mapping, gid: np.ndarray, pos: np.ndarray):
    import torch

    return torch.stack([per_window[int(g)][int(k)] for g, k in zip(gid, pos)])


def predict_rows(net: EncoderReadout, gid: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Prediction of the given rows, for example every test row in scoring order."""
    windows = sorted(set(int(g) for g in np.asarray(gid)))
    return gather_rows(forward_batches(net, windows), gid, pos).cpu().numpy()


def validation_accuracy(net: EncoderReadout, val: dict) -> float:
    """Validation accuracy: per run, the mean per-vertex correlation over that run's validation rows,
    then the mean over the runs that hold validation rows. Non-finite predictions give NaN."""
    import torch

    p = gather_rows(forward_batches(net, val["windows"]), val["gid"], val["pos"])
    if not bool(torch.isfinite(p).all()):
        return float("nan")
    y = torch.as_tensor(val["y"], device=p.device)
    scores = []
    for r in dict.fromkeys(val["run"].tolist()):
        sel = torch.as_tensor(np.flatnonzero(val["run"] == r), device=p.device)
        scores.append(pearson_mean(p[sel], y[sel]))
    return float(np.mean(scores))


def training_arrays(y_windows, mask: np.ndarray, device):
    """Training target zero outside the mask, and the mask, on the device."""
    import torch

    m = torch.as_tensor(mask)
    t = torch.where(m[..., None], torch.as_tensor(y_windows), torch.zeros((), dtype=torch.float32))
    return t.to(device), m.to(device)


def trajectory(net: EncoderReadout, eta: float, train_windows: Sequence[int], target, mask, n_train: int,
               seed: int, key: str, steps: int, on_checkpoint=None, checkpoints: Sequence[int] = ()) -> dict:
    """``steps`` AdamW updates from the current state.

    Each step sets both group rates to their base times min(t / 4, 1), runs the batch's whole
    windows through the encoder, and takes one step on ``batch_loss``. ``on_checkpoint(t)`` runs at
    each listed checkpoint, at step 0 before any update. A checkpoint at t equals a fresh run
    stopped at t, because the schedule is constant after warm-up.
    """
    import torch

    k = math.ceil(len(train_windows) / MAX_WINDOWS)
    plan = batches(train_windows, seed, key, steps)
    rec = {"steps": 0, "loss": [], "checkpoints": {}}
    with torch.enable_grad():
        for _, p in net.encoder_named():
            p.requires_grad_(True)
        opt = net.optimizer(eta)
        base = [g["lr"] for g in opt.param_groups]
        if 0 in checkpoints and on_checkpoint is not None:
            rec["checkpoints"][0] = on_checkpoint(0)
        for t, wb in enumerate(plan, start=1):
            m = warmup(t)
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * m
            idx = torch.as_tensor(wb, device=net.device)
            loss = batch_loss(net.forward(wb), target[idx], mask[idx], k, n_train)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rec["loss"].append(float(loss.detach()))
            rec["steps"] = t
            if t in checkpoints and on_checkpoint is not None:
                rec["checkpoints"][t] = on_checkpoint(t)
        for _, p in net.encoder_named():
            p.requires_grad_(False)
            p.grad = None
        net.W.grad = net.b.grad = None
    rec["finite"] = bool(np.all(np.isfinite(rec["loss"])))
    return rec


# ----------------------------------------------------------------------------- LP-FT procedure

def lpft_participant_amount(net: EncoderReadout, label: str, seconds: int, readouts: Mapping,
                            y_windows, layouts: Mapping[str, dict], validation: Mapping[str, dict],
                            test_gid: np.ndarray, test_pos: np.ndarray) -> dict:
    """Nested selection and refit of LP-FT for one participant and amount.

    ``readouts`` comes from ``lpft_readouts``. ``layouts`` holds ``trajectory_layout`` for
    "inner1" (train on MOVIE1), "inner2" (train on MOVIE2) and "refit" (both runs), at the amount's
    rows. ``validation[fold]`` holds the amount's rows of the other run (``validation_set``).
    ``y_windows`` is the participant's calibration response as windows (``rows_to_windows``).

    Each inner fold trains 32 steps at each rate from its own inner readout, with seed 33, and
    validates at steps 0, 1, 2, 4, 8, 16 and 32. The 13 candidates are scored by the mean over the
    two folds and the first within 1e-6 of the best wins. If a positive step wins, the model is
    refitted from the full-amount readout on both runs with seeds 33, 34 and 35. If step 0 wins, no
    model is refitted and the ridge personalization prediction is the result.
    """
    fold_scores = {}
    for fold in INNER_FOLDS:
        lay, val = layouts[fold], validation[fold]
        target, mask = training_arrays(y_windows, lay["mask"], net.device)
        fs = {}
        for i, eta in enumerate(LPFT_RATES):
            net.set_arm("full")
            net.reset(*readouts[fold])
            scores: dict[int, float] = {}

            def validate(step, scores=scores):
                scores[step] = validation_accuracy(net, val)
                return scores[step]

            cps = LPFT_CHECKPOINTS if i == 0 else LPFT_CHECKPOINTS[1:]
            tr = trajectory(net, eta, lay["windows"], target, mask, lay["n_train"], SELECTION_SEED,
                            lpft_key(label, seconds, fold), LPFT_STEPS, validate, cps)
            if i == 0:
                if not np.isfinite(scores[0]):
                    raise RuntimeError("a non-finite validation score at step 0")
                fs["step0"] = float(scores[0])
            fs[eta] = eligible_scores(tr["loss"], {t: v for t, v in scores.items() if t > 0})
        fold_scores[fold] = fs
        del target, mask
    cand = lpft_candidate_scores(fold_scores)
    sel = select_lpft(cand)
    out = {"selection": sel, "candidates": cand, "predictions": {}}
    if sel["step"] > 0:
        lay = layouts[REFIT]
        target, mask = training_arrays(y_windows, lay["mask"], net.device)
        for seed in SEEDS:
            net.set_arm("full")
            net.reset(*readouts["full"])
            tr = trajectory(net, sel["eta"], lay["windows"], target, mask, lay["n_train"], seed,
                            lpft_key(label, seconds, REFIT), sel["step"])
            if not tr["finite"] or tr["steps"] != sel["step"]:
                raise RuntimeError("a refit is non-finite or short")
            out["predictions"][seed] = predict_rows(net, test_gid, test_pos)
    return out


def step0_check(net: EncoderReadout, readout: tuple[np.ndarray, np.ndarray], gid: np.ndarray, pos: np.ndarray,
                ridge_prediction: np.ndarray) -> float:
    """Relative difference between the model at step 0 and ridge personalization on the given rows.

    The returned test-run predictions of the paper stay within 1e-6.
    """
    net.set_arm("full")
    net.reset(*readout)
    return relative_difference(predict_rows(net, gid, pos), ridge_prediction)


# ----------------------------------------------------------------------------- confirmation procedure

def inner_curves(net: EncoderReadout, arm: str, eta: float, readouts: Mapping, inner: Mapping[str, tuple],
                 cohort: str, label: str, amount) -> tuple[dict, bool]:
    """Validation accuracy at every checkpoint of both inner trajectories (512 steps, seed 33).

    ``inner[fold]`` is (layout, target, mask, validation) for that fold. Returns the curves and
    whether every loss and validation value was finite.
    """
    curves, finite = {}, True
    for fold in INNER_FOLDS:
        lay, target, mask, val = inner[fold]
        key = confirmation_key(cohort, label, amount, fold)
        net.set_arm(arm)
        net.reset(*readouts[fold], seed=SELECTION_SEED, key=key)
        curve: dict[int, float] = {}

        def at(t, curve=curve):
            curve[t] = validation_accuracy(net, val)
            return curve[t]

        tr = trajectory(net, eta, lay["windows"], target, mask, lay["n_train"], SELECTION_SEED, key, MAX_STEPS,
                        at, CHECKPOINTS)
        curves[fold] = curve
        finite = finite and tr["finite"] and all(math.isfinite(v) for v in curve.values())
    return curves, finite


def development_curves(net: EncoderReadout, recipe: dict, readouts: Mapping, inner: Mapping[str, tuple],
                       label: str) -> tuple[dict, bool]:
    """One HCP participant and recipe of the development, at 1,418 s, from
    ``confirmation_hcp_readouts``. Feed the curves of all participants to ``recipe_score`` and the
    scores of all recipes to ``choose_recipe``."""
    return inner_curves(net, recipe["arm"], recipe["rate"], readouts, inner, "hcp", label, HCP_DEVELOPMENT_SECONDS)


def spacetop_cell(net: EncoderReadout, recipe: dict, readouts: Mapping, inner: Mapping[str, tuple],
                  refit: tuple, label: str, amount: str, test_gid: np.ndarray, test_pos: np.ndarray) -> dict:
    """The Spacetop test for one participant and amount.

    The selected recipe and the readout-only control each run both inner trajectories from the inner
    readouts of ``spacetop_readouts``. The control trains the readout alone at the recipe's readout
    rate (0.1 times its rate), on the same batches. Steps are selected by ``policies`` for the recipe
    and by its own t_star for the control. Each positive selection is refitted on both sessions from
    the final readout with seeds 33, 34 and 35. ``refit`` is (layout, target, mask). Call
    ``net.build_cache`` on every calibration and test window before the first cell. Combine the
    result with the ridge personalization prediction through ``policy_predictions``.
    """
    arm, eta = recipe["arm"], recipe["rate"]
    curves = {}
    for a in (arm, HEAD_ONLY):
        curves[a], finite = inner_curves(net, a, eta, readouts, inner, "spacetop", label, amount)
        if not finite:
            raise RuntimeError("a non-finite value in an inner trajectory")
    pol = policies(curves[arm])
    pol["t_star_head"] = policies(curves[HEAD_ONLY])["t_star"]
    lay, target, mask = refit
    key = confirmation_key("spacetop", label, amount, REFIT)
    refits = {}
    for a, steps in ((arm, pol["refit_step"]), (HEAD_ONLY, pol["t_star_head"])):
        if steps == 0:
            continue
        for seed in SEEDS:
            net.set_arm(a)
            net.reset(*readouts["final"], seed=seed, key=key)
            tr = trajectory(net, eta, lay["windows"], target, mask, lay["n_train"], seed, key, steps)
            if not tr["finite"]:
                raise RuntimeError("a non-finite refit")
            refits[(a, seed)] = predict_rows(net, test_gid, test_pos)
    return {"policies": pol, "curves": curves, "refits": refits}


# ----------------------------------------------------------------------------- command line

def main() -> int:
    ap = argparse.ArgumentParser(description="Settings and parameter counts of LP-FT and the confirmation.")
    ap.add_argument("--checkpoint", default=None,
                    help="local copy of facebook/tribev2, to count the released encoder and adapter targets")
    args = ap.parse_args()
    print({"readout": READOUT_PARAMETERS, "encoder": ENCODER_PARAMETERS,
           "lora": {r: lora_parameters(r) for r in (8, 32)}, "recipes": [r["id"] for r in RECIPES]})
    if args.checkpoint:
        model = build_released_model(args.checkpoint)
        print({"encoder_built": encoder_parameter_count(model), "adapter_targets": len(find_lora_targets(model))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
