"""Participant specificity of compact encoding models in cortical parcels.

This module is the arithmetic of the Methods subsection "Prediction of individual-specific
responses" and of the Supplementary Note on participant specificity of compact encoding models. A
low-rank ridge model maps stimulus features, either the 2,048-d TRIBE v2 representation or its
11,008-d input features, onto a participant's residual from a group template in each Schaefer-1000
parcel. Specificity is the held-out correlation of the participant's own model minus that of one
other participant's model from the same fold, chosen by a fixed cyclic assignment. Both feature
sets go through the same calibration rows, rank and penalty grids and selection rule.

HCP and Spacetop share one engine (``score_rotation``). They differ only where the analyses
differed, and ``hcp_specificity`` and ``spacetop_specificity`` fix those choices:

    step                     HCP                                  Spacetop
    feature centering        both sets centered within each clip  neither set centered
    confounds                none                                 15 channels, expanded, regressed
    z-score within run       sample SD (ddof 1)                   population SD (ddof 0)
    held out per rotation    one of four movie runs               one of four sessions
    calibration rows         all rows of the other three runs     662 rows from each other session
    parcel correlation       z-score product, 1e-8 stabilizer     Pearson, constant parcels skipped
    summary unit             family unit (89)                     participant (79)
    sign-flip test           one-sided, on family means           two-sided, on absolute values

How this differs from ``methods.common``. The accuracy here is a mean over 1,000 parcels of a
correlation on the residual, not a mean over 18,954 vertices of the full response. The ridge has no
intercept and acts on unit-variance principal components, with a rank and a penalty chosen
together from ``PENALTIES`` (10^0 to 10^7), not from ``common.GRID``. The HCP summary seeds its
bootstrap with ``seed + 1`` and its sign flips with ``seed``, the reverse of
``common.family_equal_summary``, and its test is one-sided. The Spacetop sign flip acts on absolute
values. The intervals reuse ``common.bootstrap_ci``, which draws the same resamples as the original
code.

The HCP analysis used 174 participants in 89 family units with responses already averaged within
parcels. That is a different input from the vertex-level data contract in ``methods.common``, so
the drivers take arrays as arguments and load nothing themselves.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from sklearn.utils.extmath import randomized_svd

from methods.common import N_DRAWS, bootstrap_ci

#: Feature sets, in the fixed order that sets each projection seed. The names match the arrays
#: read by ``common.load_features``.
FEATURE_SETS = ("representation", "inputs")
#: Ranks searched, identical for both feature sets. Components are nested, so the rank-r design
#: is the first r columns.
RANKS = (5, 10, 20, 30, 50, 100, 300, 600, 1000)
#: Ridge penalties searched, 10^0 to 10^7, identical for both feature sets. Every component has
#: unit calibration variance, so shrinkage of a component fitted on n rows is about n / (n + a).
PENALTIES = tuple(float(10.0 ** k) for k in range(8))
#: Power iterations of the randomized SVD.
SVD_N_ITER = 7
#: Projection seed = FEATURE_STRIDE * feature-set index + HELD_OUT_STRIDE * held-out index.
FEATURE_STRIDE, HELD_OUT_STRIDE = 1009, 7919
N_FOLDS = 5
N_PARCELS = 1000
#: Spacetop calibration rows kept from each calibration session, 1,986 per rotation.
SPACETOP_ROWS_PER_SESSION = 662
#: Base seed of the Spacetop intervals and sign-flip tests.
SPACETOP_SEED = 20260824

CONVENTIONS = ("hcp", "spacetop")


# ----------------------------------------------------------------------------- responses

def parcel_means(series: np.ndarray, labels: np.ndarray, n_parcels: int = N_PARCELS) -> np.ndarray:
    """Unweighted mean of a (T, V) series over the vertices of each parcel.

    ``labels`` holds 1 to ``n_parcels`` for parcel members and 0 for unlabeled vertices, in the
    17-network order with the left hemisphere first. A parcel with no vertex returns zeros.

    The released analysis applied this to fsLR cortical grayordinates labeled with the dense
    Schaefer-1000 file (in Spacetop through ``wb_command -cifti-parcellate -method MEAN``). The
    vertex data in ``methods.common`` are on fsaverage5. The same function applies there with the
    fsaverage5 annotation, but that samples each parcel differently and does not reproduce the
    released values exactly.
    """
    x = np.asarray(series, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if x.ndim != 2 or labels.shape != (x.shape[1],):
        raise ValueError(f"series {x.shape} and labels {labels.shape} do not match")
    out = np.zeros((x.shape[0], n_parcels))
    for p in range(1, n_parcels + 1):
        members = labels == p
        if members.any():
            out[:, p - 1] = x[:, members].mean(axis=1)
    return out


def standardize_run_hcp(responses: np.ndarray) -> np.ndarray:
    """HCP: z-score every participant's parcel series over the rows of one run.

    Input (participants, rows, parcels). Uses the sample standard deviation and a scale of 1 for a
    constant parcel. The values pass through float32, as they were stored before the templates were
    built.
    """
    raw = np.asarray(responses, dtype=np.float64)
    scale = raw.std(axis=1, ddof=1, keepdims=True)
    scale[scale <= np.finfo(float).eps] = 1.0
    return ((raw - raw.mean(axis=1, keepdims=True)) / scale).astype(np.float32).astype(np.float64)


def standardize_run_spacetop(parcels: np.ndarray) -> np.ndarray:
    """Spacetop: z-score one participant's (rows, parcels) run with the population standard
    deviation, floored at 1e-12, stored as float32."""
    x = np.asarray(parcels, dtype=np.float64)
    return ((x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-12)).astype(np.float32)


def confound_design(channels: np.ndarray, clip_lengths: Sequence[int]) -> np.ndarray:
    """Nuisance design of one Spacetop run, built from its 15 confound channels.

    ``channels`` is (rows, 15) on the response rows of the run, in this column order: six
    rigid-body motion parameters, their six temporal derivatives, framewise displacement, and the
    mean cerebrospinal-fluid and white-matter signals. The channels must already carry the same
    high-pass filter as the BOLD data (FSL ``-bptf`` with sigma 0.5 * 2000 s / TR) and the same
    per-clip, onset-aligned averaging onto one-second rows. The squares and differences are formed
    after that averaging.

    Columns: the 12 motion columns and their squares, displacement and its square, the two tissue
    means, their first differences over the run's rows and their squares, and one indicator per
    retained clip.
    """
    c = np.asarray(channels, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 15:
        raise ValueError(f"expected (rows, 15) channels, got {c.shape}")
    spans = clip_spans(clip_lengths)
    if spans[-1][1] != c.shape[0]:
        raise ValueError(f"clip lengths cover {spans[-1][1]} rows, channels have {c.shape[0]}")
    motion, displacement, tissue = c[:, :12], c[:, 12:13], c[:, 13:15]
    differences = np.vstack([np.zeros((1, 2)), np.diff(tissue, axis=0)])
    indicators = np.zeros((c.shape[0], len(spans)))
    for k, (a, b) in enumerate(spans):
        indicators[a:b, k] = 1.0
    return np.hstack([motion, motion ** 2, displacement, displacement ** 2,
                      tissue, differences, tissue ** 2, indicators])


def regress_confounds(parcels: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Remove the nuisance design from one Spacetop run, then z-score the run again.

    Least squares through the pseudoinverse, with an intercept and without constant columns, so a
    rank-deficient design cannot fail silently.
    """
    y = np.asarray(parcels, dtype=np.float64)
    d = np.asarray(design, dtype=np.float64)
    keep = d.std(axis=0) > 1e-12
    d = np.hstack([np.ones((d.shape[0], 1)), d[:, keep]])
    return standardize_run_spacetop(y - d @ (np.linalg.pinv(d) @ y))


# ----------------------------------------------------------------------------- features

def clip_spans(clip_lengths: Sequence[int]) -> list[tuple[int, int]]:
    """(start, stop) rows of consecutive clips from their retained lengths."""
    edges = np.concatenate([[0], np.cumsum([int(n) for n in clip_lengths])])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def center_within_clips(features: np.ndarray, clip_lengths: Sequence[int]) -> np.ndarray:
    """HCP: subtract from every retained clip of one run its own feature means.

    Applied identically to both feature sets. The lengths are the retained rows of each clip, the
    clip window minus the five-second lag, and must tile the run.
    """
    x = np.array(features, dtype=np.float64, copy=True)
    spans = clip_spans(clip_lengths)
    if spans[-1][1] != x.shape[0]:
        raise ValueError(f"clip lengths cover {spans[-1][1]} rows, features have {x.shape[0]}")
    for a, b in spans:
        x[a:b] -= x[a:b].mean(axis=0, keepdims=True)
    return x


def phase_randomize(features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Phase-randomization control: new Fourier phases for every feature column of one run.

    Each column keeps its amplitude spectrum, and so its power spectrum and mean, while its timing
    relative to the stimulus is destroyed. Each column gets its own uniform random phases. The
    zero-frequency term and, for an even number of rows, the Nyquist term stay unchanged so the
    series stays real.

    In the supplementary note the control replaced the TRIBE v2 representation in every run and
    held the rank at 50. Its released result came from an earlier fixed-rank version of this
    pipeline whose code is not part of this release. This function implements the control as the
    note describes it. Its penalty, its seed and whether phases were drawn per run or per clip in
    the original are not recorded here, so a rerun is not expected to reproduce the released value
    exactly. To run the control, pass the randomized representation with ``ranks=(50,)``.
    """
    x = np.asarray(features, dtype=np.float64)
    n_rows = x.shape[0]
    spectrum = np.fft.rfft(x, axis=0)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=spectrum.shape)
    phases[0] = 0.0
    if n_rows % 2 == 0:
        phases[-1] = 0.0
    return np.fft.irfft(spectrum * np.exp(1j * phases), n=n_rows, axis=0)


def projection_seed(feature_index: int, held_out_index: int) -> int:
    """Seed of the randomized SVD for one feature set and one held-out run or session."""
    return FEATURE_STRIDE * int(feature_index) + HELD_OUT_STRIDE * int(held_out_index)


def standardized_components(features: np.ndarray, calibration_rows: np.ndarray, max_rank: int,
                            seed: int) -> np.ndarray:
    """Leading principal components of one feature set, at unit calibration variance.

    The feature mean, the axes (``sklearn.utils.extmath.randomized_svd`` with ``n_iter=7``,
    ``flip_sign=True`` and an integer ``random_state``) and each component's mean and sample
    standard deviation all come from the calibration rows. Every row, held-out rows included, is
    then transformed with those fixed statistics. Returns (rows, max_rank).
    """
    x = np.asarray(features, dtype=np.float64)
    calibration_rows = np.asarray(calibration_rows, dtype=bool)
    block = x[calibration_rows]
    limit = min(block.shape[0] - 1, block.shape[1])
    if max_rank > limit:
        raise ValueError(f"rank {max_rank} exceeds the {limit} components this design supports")
    mean = block.mean(axis=0, keepdims=True)
    _, _, vt = randomized_svd(block - mean, n_components=max_rank, n_iter=SVD_N_ITER,
                              random_state=seed, flip_sign=True)
    scores = (x - mean) @ vt.T
    calibration_scores = scores[calibration_rows]
    score_sd = calibration_scores.std(axis=0, ddof=1, keepdims=True)
    if np.any(score_sd <= np.finfo(float).eps):
        raise ValueError("a retained component has no calibration variance")
    return (scores - calibration_scores.mean(axis=0, keepdims=True)) / score_sd


# ----------------------------------------------------------------------------- residual target

def fold_residuals(responses: np.ndarray, run_of_row: np.ndarray, inside: np.ndarray,
                   outside: np.ndarray, calibration_rows: np.ndarray, convention: str) -> np.ndarray:
    """Residual of each member of one fold from that fold's group template.

    ``responses`` is (participants, rows, parcels), z-scored within run. For every run the template
    is the mean response of the participants outside the fold, minus its own mean over the run's
    rows. In HCP relatives share a fold, so the template contains no relative of the participant.
    Each member gets one weight per parcel, the pooled least-squares coefficient of their response
    on the template over the calibration rows alone. The residual is the response minus the
    weighted template on every row, held-out rows included. The held-out response therefore never
    sets its own weight, but the held-out template still comes from other participants' responses
    to the same stimulus.

    HCP sets the weight of a parcel with a degenerate template to 0. Spacetop floors the
    denominator at 1e-12 and stores the residual as float32. Returns (members, rows, parcels).
    """
    _check_convention(convention)
    run_of_row = np.asarray(run_of_row)
    calibration_rows = np.asarray(calibration_rows, dtype=bool)
    template = np.empty(responses.shape[1:], dtype=np.float64)
    for run in dict.fromkeys(run_of_row.tolist()):
        rows = np.flatnonzero(run_of_row == run)
        group = responses[np.ix_(outside, rows)].mean(axis=0, dtype=np.float64)
        template[rows] = group - group.mean(axis=0)
    y = np.asarray(responses[inside], dtype=np.float64)
    t_cal = template[calibration_rows]
    numerator = np.einsum("tp,itp->ip", t_cal, y[:, calibration_rows])
    denominator = np.sum(t_cal * t_cal, axis=0)
    if convention == "hcp":
        weight = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                           where=denominator > np.finfo(float).eps)
    else:
        weight = numerator / np.maximum(denominator, 1e-12)
    residual = y - weight[:, None, :] * template[None]
    if convention == "spacetop":
        residual = residual.astype(np.float32).astype(np.float64)
    return residual


# ----------------------------------------------------------------------------- accuracy

def own_correlation(prediction: np.ndarray, target: np.ndarray, convention: str) -> np.ndarray:
    """Mean over parcels of each participant's correlation over rows between prediction and target.

    Inputs (participants, rows, parcels). HCP correlates z-scores whose population standard
    deviation carries a 1e-8 stabilizer, so a constant parcel scores 0 and still counts. Spacetop
    uses the plain Pearson correlation and skips a constant parcel. Returns (participants,).
    """
    _check_convention(convention)
    p, t = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if convention == "hcp":
        return np.nanmean(np.mean(_hcp_z(p) * _hcp_z(t), axis=1), axis=1)
    pc, tc = p - p.mean(axis=1, keepdims=True), t - t.mean(axis=1, keepdims=True)
    num = np.sum(pc * tc, axis=1)
    den = np.sqrt(np.sum(pc * pc, axis=1) * np.sum(tc * tc, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(den > 0, num / den, np.nan), axis=1)


def pairwise_correlation(prediction: np.ndarray, target: np.ndarray, convention: str) -> np.ndarray:
    """``C[i, j]``: parcel-mean correlation of participant j's prediction with participant i's target.

    The same statistic as ``own_correlation`` for every pair of fold members at once, so the
    diagonal is the own accuracy. Returns (members, members).
    """
    _check_convention(convention)
    p, t = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 3:
        raise ValueError("prediction and target must match (participants, rows, parcels)")
    n = p.shape[0]
    if convention == "hcp":
        pz, tz = _hcp_z(p).reshape(n, -1), _hcp_z(t).reshape(n, -1)
        return (tz @ pz.T) / pz.shape[1]
    pc, tc = p - p.mean(axis=1, keepdims=True), t - t.mean(axis=1, keepdims=True)
    num = np.einsum("itq,jtq->ijq", tc, pc, optimize=True)
    den = np.sqrt(np.sum(tc * tc, axis=1))[:, None, :] * np.sqrt(np.sum(pc * pc, axis=1))[None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(den > 0, num / den, np.nan), axis=2)


def _hcp_z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)


def _check_convention(convention: str) -> None:
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")


# ----------------------------------------------------------------------------- low-rank ridge

def _stack(block: np.ndarray) -> np.ndarray:
    """(participants, rows, parcels) to (rows, participants * parcels), participant-major."""
    return block.transpose(1, 0, 2).reshape(block.shape[1], -1)


def ridge_path(x_fit: np.ndarray, x_eval: np.ndarray, y_fit: np.ndarray,
               ranks: Sequence[int] = RANKS, penalties: Sequence[float] = PENALTIES):
    """Yield (rank index, penalty index, prediction) for every cell of the grid.

    Ridge without intercept on the first ``rank`` components. One symmetric eigendecomposition of
    X'X per rank serves every penalty, and the result equals solving (X'X + a I) W = X'Y.
    """
    for ri, rank in enumerate(ranks):
        a = x_fit[:, :rank]
        eigenvalues, vectors = np.linalg.eigh(a.T @ a)
        rotated = vectors.T @ (a.T @ y_fit)
        basis = x_eval[:, :rank] @ vectors
        for pi, penalty in enumerate(penalties):
            yield ri, pi, basis @ (rotated / (eigenvalues + penalty)[:, None])


def select_cells(components: np.ndarray, residual: np.ndarray, calibration_rows: np.ndarray,
                 group_of_row: np.ndarray, convention: str, ranks: Sequence[int] = RANKS,
                 penalties: Sequence[float] = PENALTIES) -> tuple[np.ndarray, np.ndarray]:
    """Rank and penalty of each participant, chosen on calibration data only.

    Each calibration run (HCP) or session (Spacetop) is left out once. Models fitted on the other
    calibration rows predict it, and each cell is scored by the participant's own accuracy,
    averaged over the inner folds. No other participant's accuracy enters the choice. Ties go to
    the smaller rank, then the smaller penalty. Returns (rank index, penalty index) arrays.
    """
    calibration_rows = np.asarray(calibration_rows, dtype=bool)
    group_of_row = np.asarray(group_of_row)
    groups = list(dict.fromkeys(group_of_row[calibration_rows].tolist()))
    n, _, n_parcels = residual.shape
    score = np.zeros((n, len(ranks), len(penalties)))
    for left_out in groups:
        fit = calibration_rows & (group_of_row != left_out)
        held = calibration_rows & (group_of_row == left_out)
        target = residual[:, held]
        for ri, pi, prediction in ridge_path(components[fit], components[held],
                                             _stack(residual[:, fit]), ranks, penalties):
            prediction = prediction.reshape(target.shape[1], n, n_parcels).transpose(1, 0, 2)
            score[:, ri, pi] += own_correlation(prediction, target, convention)
    score /= len(groups)
    best = np.argmax(score.reshape(n, -1), axis=1)       # first maximum in rank-major order
    return np.unravel_index(best, (len(ranks), len(penalties)))


def fit_and_predict(components: np.ndarray, residual: np.ndarray, calibration_rows: np.ndarray,
                    test_rows: np.ndarray, rank: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    """Refit each participant on all calibration rows at their own cell and predict the held-out rows.

    Returns (participants, held-out rows, parcels).
    """
    calibration_rows = np.asarray(calibration_rows, dtype=bool)
    test_rows = np.asarray(test_rows, dtype=bool)
    n, _, n_parcels = residual.shape
    out = np.empty((n, int(test_rows.sum()), n_parcels))
    x_fit, x_test = components[calibration_rows], components[test_rows]
    for r in sorted(set(np.asarray(rank).tolist())):
        members = np.flatnonzero(rank == r)
        a = x_fit[:, :r]
        eigenvalues, vectors = np.linalg.eigh(a.T @ a)
        basis = x_test[:, :r] @ vectors
        y_fit = _stack(residual[members][:, calibration_rows])
        rotated = (vectors.T @ (a.T @ y_fit)).reshape(r, len(members), n_parcels)
        for k, i in enumerate(members):
            out[i] = basis @ (rotated[:, k] / (eigenvalues + penalty[i])[:, None])
    return out


# ----------------------------------------------------------------------------- own minus other

def cyclic_donors(families: Sequence[str]) -> np.ndarray:
    """Donor of each fold member, as positions within the fold.

    The first cyclic shift of the fold order that pairs nobody with a member of their own family
    unit. Spacetop has no pedigree, so every participant is their own unit and the shift is one.
    """
    families = np.asarray(families)
    n = len(families)
    for shift in range(1, n):
        candidate = (np.arange(n) + shift) % n
        if np.all(families[candidate] != families):
            return candidate
    raise ValueError("no cyclic shift avoids pairing relatives")


def own_and_other(pairwise: np.ndarray, families: Sequence[str]) -> dict[str, np.ndarray]:
    """Own accuracy, cyclic donor accuracy and mean accuracy of every eligible other member.

    The donor and the eligible others are fold members from a different family unit. The
    specificity of the paper is ``own - donor``. ``own - all_other`` is the comparator that
    averages over every eligible donor and is read from the same matrix.
    """
    families = np.asarray(families)
    n = len(families)
    donors = cyclic_donors(families)
    eligible = families[:, None] != families[None, :]
    usable = eligible & np.isfinite(pairwise)
    count = usable.sum(axis=1)
    total = np.where(usable, pairwise, 0.0).sum(axis=1)
    return {"own": np.diag(pairwise).copy(),
            "donor": pairwise[np.arange(n), donors].copy(),
            "all_other": np.divide(total, count, out=np.full(n, np.nan), where=count > 0)}


def score_rotation(responses: np.ndarray, run_of_row: np.ndarray, components: Mapping[str, np.ndarray],
                   calibration_rows: np.ndarray, test_rows: np.ndarray, group_of_row: np.ndarray,
                   folds: np.ndarray, families: np.ndarray, convention: str,
                   ranks: Sequence[int] = RANKS,
                   penalties: Sequence[float] = PENALTIES) -> dict[str, dict[str, np.ndarray]]:
    """One held-out run or session: residuals, selection, refit and own-minus-other accuracy.

    For every outer fold, the residual of its members is formed once and shared by both feature
    sets. Each feature set then selects, refits and predicts, and the pairwise matrix over the fold
    members gives own, donor and all-other accuracy. Returns, per feature set, (participants,)
    arrays ``own``, ``donor``, ``all_other``, ``rank`` and ``penalty``.
    """
    n = responses.shape[0]
    folds, families = np.asarray(folds), np.asarray(families)
    out = {name: {key: np.full(n, np.nan) for key in ("own", "donor", "all_other", "rank", "penalty")}
           for name in components}
    for fold in np.unique(folds):
        inside, outside = np.flatnonzero(folds == fold), np.flatnonzero(folds != fold)
        residual = fold_residuals(responses, run_of_row, inside, outside, calibration_rows, convention)
        target = residual[:, np.asarray(test_rows, dtype=bool)]
        for name, comp in components.items():
            ri, pi = select_cells(comp, residual, calibration_rows, group_of_row, convention,
                                  ranks, penalties)
            rank, penalty = np.asarray(ranks)[ri], np.asarray(penalties, dtype=float)[pi]
            prediction = fit_and_predict(comp, residual, calibration_rows, test_rows, rank, penalty)
            scores = own_and_other(pairwise_correlation(prediction, target, convention),
                                   families[inside])
            for key, value in scores.items():
                out[name][key][inside] = value
            out[name]["rank"][inside] = rank
            out[name]["penalty"][inside] = penalty
    return out


# ----------------------------------------------------------------------------- statistics

def family_specificity_summary(values: np.ndarray, families: Sequence[str], seed: int = 0,
                               n_draws: int = N_DRAWS) -> dict:
    """HCP: family-equal mean of (participants, held-out runs) values, with its interval and test.

    Each participant's values are averaged over the held-out runs, then within each family unit,
    then equally over units. The 95% interval resamples units (``bootstrap_ci`` with seed
    ``seed + 1``). The sign-flip test flips unit means (seed ``seed``) and is one-sided, the
    fraction of null means at or above the observed mean.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[:, None] if v.ndim == 1 else v
    families = np.asarray(families)
    participant = np.nanmean(v, axis=1)
    units = np.unique(families)
    unit_means = np.array([np.nanmean(participant[families == u]) for u in units])
    observed = float(unit_means.mean())
    flips = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_draws, len(unit_means)))
    null = np.mean(flips * unit_means, axis=1)
    return {"family_equal_mean": observed,
            "ci95_family_bootstrap": bootstrap_ci(unit_means, seed + 1, n_draws),
            "p_greater_family_signflip": float((np.sum(null >= observed) + 1) / (n_draws + 1)),
            "n_families": int(len(units)), "n_participants": int(len(participant)),
            "n_positive_families": int(np.sum(unit_means > 0)),
            "family_quantiles": {f"q{int(q * 100):02d}": float(np.quantile(unit_means, q))
                                 for q in (0.10, 0.25, 0.50, 0.75, 0.90)}}


def family_equal_by_column(values: np.ndarray, families: Sequence[str]) -> np.ndarray:
    """HCP: family-equal mean of each column, one per held-out run."""
    v = np.asarray(values, dtype=np.float64)
    families = np.asarray(families)
    units = np.unique(families)
    return np.array([np.mean([np.nanmean(v[families == u, k]) for u in units])
                     for k in range(v.shape[1])])


def absolute_signflip_p(values: np.ndarray, seed: int, n_draws: int = N_DRAWS) -> float:
    """Spacetop: two-sided sign-flip p, flipping the signs of the absolute values.

    Flipping |d| and flipping d give the same null distribution, but not the same draws, so this
    is kept apart from ``common.signflip_p``. The smallest attainable p is 1 / (n_draws + 1).
    """
    d = np.asarray(values, dtype=np.float64)
    flips = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_draws, d.size))
    null = (flips * np.abs(d)).mean(axis=1)
    return float((np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n_draws + 1))


def participant_contrast(values: np.ndarray, by_rotation: np.ndarray, seed_interval: int,
                         seed_test: int, n_draws: int = N_DRAWS) -> dict:
    """Spacetop: participant mean of a contrast, its interval, test and per-rotation means.

    ``values`` is (participants,), the contrast averaged over rotations. ``by_rotation`` is
    (participants, rotations).
    """
    d = np.asarray(values, dtype=np.float64)
    per_rotation = np.asarray(by_rotation, dtype=np.float64).mean(axis=0)
    return {"mean": float(d.mean()),
            "ci95_participant_bootstrap": bootstrap_ci(d, seed_interval, n_draws),
            "p_two_sided_signflip": absolute_signflip_p(d, seed_test, n_draws),
            "n_positive_participants": int((d > 0).sum()), "n": int(d.size),
            "per_rotation": [float(x) for x in per_rotation],
            "positive_rotations": int((per_rotation > 0).sum())}


# ----------------------------------------------------------------------------- cohorts

def hcp_specificity(responses: Mapping[str, np.ndarray],
                    features: Mapping[str, Mapping[str, np.ndarray]],
                    clip_lengths: Mapping[str, Sequence[int]], folds: np.ndarray,
                    families: Sequence[str], ranks: Sequence[int] = RANKS,
                    penalties: Sequence[float] = PENALTIES) -> dict:
    """HCP specificity, four rotations each holding out one movie run.

    ``responses[run]`` is (participants, rows, 1000) parcel responses of one run, rows aligned with
    the stimulus (stimulus second t paired with response second t + 5), before z-scoring.
    ``features[name][run]`` is (rows, d) for each name in ``FEATURE_SETS``. ``clip_lengths[run]``
    lists the retained rows of each clip. ``folds`` holds the outer fold (0 to 4) of each
    participant, with every family unit inside one fold, and ``families`` their family unit.

    Both feature sets are centered within each clip, the responses are z-scored within run, and the
    three other runs calibrate each rotation. Returns per-participant arrays (participants, runs)
    under ``per_participant`` and the summaries reported in the paper under ``specificity``.
    """
    runs = tuple(responses)
    y = np.concatenate([standardize_run_hcp(responses[r]) for r in runs], axis=1)
    run_of_row = np.concatenate([np.full(responses[r].shape[1], k) for k, r in enumerate(runs)])
    x = {name: np.concatenate([center_within_clips(features[name][r], clip_lengths[r]) for r in runs])
         for name in FEATURE_SETS}
    folds, families = np.asarray(folds), np.asarray(families).astype(str)
    n = y.shape[0]
    per = {name: {key: np.full((n, len(runs)), np.nan)
                  for key in ("own", "donor", "all_other", "rank", "penalty")} for name in FEATURE_SETS}
    for t in range(len(runs)):
        calibration, test = run_of_row != t, run_of_row == t
        comps = {name: standardized_components(x[name], calibration, max(ranks), projection_seed(i, t))
                 for i, name in enumerate(FEATURE_SETS)}
        scores = score_rotation(y, run_of_row, comps, calibration, test, run_of_row, folds, families,
                                "hcp", ranks, penalties)
        for name in FEATURE_SETS:
            for key, value in scores[name].items():
                per[name][key][:, t] = value

    rep, inp = per["representation"], per["inputs"]
    cyclic = {name: per[name]["own"] - per[name]["donor"] for name in FEATURE_SETS}
    other = {name: per[name]["own"] - per[name]["all_other"] for name in FEATURE_SETS}
    difference = cyclic["representation"] - cyclic["inputs"]
    return {
        "runs": list(runs),
        "specificity": {
            "representation": family_specificity_summary(cyclic["representation"], families, seed=0),
            "inputs": family_specificity_summary(cyclic["inputs"], families, seed=0),
            "representation_minus_inputs": family_specificity_summary(difference, families, seed=0),
            "difference_by_held_out_run": dict(zip(runs, map(float, family_equal_by_column(
                difference, families)))),
        },
        "all_other_comparator": {
            "representation": family_specificity_summary(other["representation"], families, seed=2),
            "inputs": family_specificity_summary(other["inputs"], families, seed=3),
            "representation_minus_inputs": family_specificity_summary(
                other["representation"] - other["inputs"], families, seed=4),
        },
        "own_accuracy": {
            "representation": family_specificity_summary(rep["own"], families, seed=0),
            "inputs": family_specificity_summary(inp["own"], families, seed=0),
        },
        "per_participant": per,
    }


def capped_calibration_rows(session_of_row: np.ndarray, clip_of_row: np.ndarray, held_out: str,
                            sessions: Sequence[str],
                            per_session: int = SPACETOP_ROWS_PER_SESSION) -> np.ndarray:
    """Spacetop: the calibration rows of one rotation, ``per_session`` from each other session.

    Whole clips in stored order until the budget would be exceeded, then the last admitted clip is
    cut at its tail, so every rotation and participant has the same calibration duration.
    """
    session_of_row, clip_of_row = np.asarray(session_of_row), np.asarray(clip_of_row)
    mask = np.zeros(session_of_row.size, dtype=bool)
    for session in sessions:
        if session == held_out:
            continue
        taken = 0
        for clip in dict.fromkeys(clip_of_row[session_of_row == session].tolist()):
            room = per_session - taken
            if room <= 0:
                break
            use = np.flatnonzero((session_of_row == session) & (clip_of_row == clip))[:room]
            mask[use] = True
            taken += use.size
        if taken != per_session:
            raise ValueError(f"{session}: {taken} calibration rows, expected {per_session}")
    return mask


def spacetop_specificity(responses: np.ndarray, session_of_row: np.ndarray, run_of_row: np.ndarray,
                         clip_of_row: np.ndarray, features: Mapping[str, np.ndarray],
                         sessions: Sequence[str] | None = None, folds: np.ndarray | None = None,
                         ranks: Sequence[int] = RANKS,
                         penalties: Sequence[float] = PENALTIES) -> dict:
    """Spacetop specificity endpoint, four rotations each holding out one session.

    ``responses`` is (participants, rows, 1000), every run already z-scored and, for the primary
    analysis, passed through ``regress_confounds``. The row labels give each row's session, run and
    clip. ``features[name]`` is (rows, d) for each name in ``FEATURE_SETS``, not centered.
    ``folds`` defaults to participant position modulo 5, with participants in sorted ID order.

    A participant's specificity is own minus cyclic donor, averaged over the four rotations. The
    contrast between feature sets is summarized over participants with seeds derived from
    ``SPACETOP_SEED``.
    """
    session_of_row = np.asarray(session_of_row)
    sessions = tuple(dict.fromkeys(session_of_row.tolist())) if sessions is None else tuple(sessions)
    n = responses.shape[0]
    folds = np.arange(n) % N_FOLDS if folds is None else np.asarray(folds)
    families = np.arange(n).astype(str)            # no pedigree: every participant is a unit
    per = {name: {key: np.full((n, len(sessions)), np.nan)
                  for key in ("own", "donor", "all_other", "rank", "penalty")} for name in FEATURE_SETS}
    for s, held_out in enumerate(sessions):
        calibration = capped_calibration_rows(session_of_row, clip_of_row, held_out, sessions)
        test = session_of_row == held_out
        comps = {name: standardized_components(features[name], calibration, max(ranks),
                                               projection_seed(i, s))
                 for i, name in enumerate(FEATURE_SETS)}
        scores = score_rotation(responses, run_of_row, comps, calibration, test, session_of_row,
                                folds, families, "spacetop", ranks, penalties)
        for name in FEATURE_SETS:
            for key, value in scores[name].items():
                per[name][key][:, s] = value

    cyclic = {name: per[name]["own"] - per[name]["donor"] for name in FEATURE_SETS}
    other = {name: per[name]["own"] - per[name]["all_other"] for name in FEATURE_SETS}
    endpoint = {name: cyclic[name].mean(axis=1) for name in FEATURE_SETS}
    return {
        "sessions": list(sessions),
        "specificity": {
            name: {"mean": float(endpoint[name].mean()),
                   "ci95_participant_bootstrap": bootstrap_ci(endpoint[name], SPACETOP_SEED + 1),
                   "n_positive_participants": int((endpoint[name] > 0).sum())}
            for name in FEATURE_SETS},
        "representation_minus_inputs": participant_contrast(
            endpoint["representation"] - endpoint["inputs"],
            cyclic["representation"] - cyclic["inputs"], SPACETOP_SEED + 2, SPACETOP_SEED + 3),
        "all_other_comparator": participant_contrast(
            (other["representation"] - other["inputs"]).mean(axis=1),
            other["representation"] - other["inputs"], SPACETOP_SEED + 4, SPACETOP_SEED + 5),
        "per_participant": per,
    }
