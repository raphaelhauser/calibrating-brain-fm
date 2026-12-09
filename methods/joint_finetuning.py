"""Joint fine-tuning of TRIBE v2, reconstructed from its released code and configuration.

This module implements the Methods paragraph "Joint fine-tuning" and the reconstruction note of the
Supplementary Information. One model is trained for each evaluation participant and seed, on the
participant's population (every cohort participant outside the participant's family fold) together
with the participant. The released resize code factorizes the readout at rank 128 into a projection
that every participant shares and one readout block per participant, plus one block for subject
dropout. Every parameter after the frozen feature extractors is trained for one epoch with the
released optimizer, schedule, batch size and dropouts. The participant's own block then predicts the
test runs, and accuracy is averaged over three seeds.

The model comes from the released ``tribev2`` package and the ``facebook/tribev2`` checkpoint. The
code relies on these parts of it: ``tribev2.main.TribeExperiment._init_module`` (the resize branch
that builds the rank-128 readout), ``neuraltrain.models.BaseModelConfig`` and ``exca.ConfDict`` (the
released model configuration), and the model attributes ``projectors``, ``transformer_forward``,
``low_rank_head``, ``predictor`` (with ``weights`` and ``bias``) and ``pooler``.

The window geometry, the parameter counts and a NumPy reference of the rank-128 initialization import
without torch. Everything that trains or predicts imports torch when it is called.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import numpy as np

from methods.common import LAG, N_MESH

# ----------------------------------------------------------------------------- settings

#: Rank of the readout factorization, the width of the shared projection.
RANK = 128
#: Width of the transformer output that the shared projection reads.
TRANSFORMER_DIM = 1152
#: Released optimizer (config.yaml, optim): Adam, learning rate 1e-4, no weight decay.
LR = 1e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.0
#: Released schedule: OneCycleLR with a 10% warm-up, stepped after every optimizer step. Every other
#: argument keeps its torch default (div_factor 25, final_div_factor 1e4, cosine annealing, and
#: cycle_momentum on, so Adam's first beta cycles between 0.95 and 0.85).
PCT_START = 0.1
#: Released batch size, in 100-s windows. The last partial batch is kept.
BATCH = 8
#: Modality order of the feature dictionary. Bit i of a dropout pattern drops modality i.
MODALITIES = ("text", "audio", "video")
#: Released dropouts. Each modality of each window is dropped with probability 0.3 after its
#: projector. Each window goes to the subject-dropout block with probability 0.1.
MODALITY_DROPOUT = 0.3
SUBJECT_DROPOUT = 0.1
#: Seeds of the three models per evaluation participant.
SEEDS = (33, 34, 35)
#: Seconds per window. Features arrive at 2 Hz (200 samples) and the pooler returns 100 rows.
WINDOW = 100
#: Non-overlapping windows cut from each run from its onset. In HCP eight of them cover every
#: retained row of every run, so each participant contributes 16 calibration windows.
WINDOWS_PER_RUN = 8

#: Parameters of one readout block: 128 x 20,484 weights and one bias per vertex.
BLOCK_PARAMETERS = RANK * N_MESH + N_MESH                                   # 2,642,436
#: Parameters after the frozen extractors outside the readout blocks: the modality projectors, the
#: transformer and the shared 1,152-to-128 projection (no bias). The released model's 1,152-to-2,048
#: layer has 2,359,296 weights, so the released encoder minus that layer holds 132,874,385.
ENCODER_WITHOUT_FINAL_LAYER = 132_874_385
SHARED_PARAMETERS = ENCODER_WITHOUT_FINAL_LAYER + RANK * TRANSFORMER_DIM    # 133,021,841
#: sha256 of the released best.ckpt that every reported number used.
RELEASED_CHECKPOINT_SHA256 = "9c79ffff6b642b7b0c71d558c935fb3fa33f2788bfb509feead94fafbba2f321"

HEAD_KEYS = ("low_rank_head.weight", "predictor.weights", "predictor.bias")


def parameter_count(n_blocks: int) -> dict:
    """Trained parameters of a joint model with ``n_blocks`` readout blocks.

    A model trained on n participants has n + 1 blocks, one of them for subject dropout. The largest
    population, 141 people plus the participant, gives 143 blocks and 510,890,189 parameters.
    """
    return {"shared_after_extractors": SHARED_PARAMETERS, "per_block": BLOCK_PARAMETERS,
            "blocks": int(n_blocks), "total": SHARED_PARAMETERS + int(n_blocks) * BLOCK_PARAMETERS}


# ----------------------------------------------------------------------------- windows and rows

def stream(seed: int, key: str) -> np.random.Generator:
    """The one random generator of a training run, keyed by seed and a text key."""
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def window_position(response_trs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Window and row within the window of the stimulus second paired with each response TR.

    Response TR t pairs with stimulus second t - LAG, which lies in window (t - LAG) // 100 at
    position (t - LAG) % 100.
    """
    return np.divmod(np.asarray(response_trs, dtype=np.int64) - LAG, WINDOW)


def window_arrays(y_rows: np.ndarray, response_trs: np.ndarray,
                  n_windows: int = WINDOWS_PER_RUN) -> tuple[np.ndarray, np.ndarray]:
    """One run's targets as windows.

    Input: (T, V) targets at the run's retained rows and their response TRs. Output: (n_windows,
    100, V) float32 targets and the (n_windows, 100) mask of the rows that enter the loss. Positions
    without a retained row hold zero and are masked out.
    """
    y = np.asarray(y_rows, dtype=np.float32)
    w, k = window_position(response_trs)
    if w.min() < 0 or w.max() >= n_windows:
        raise ValueError("a retained row lies outside the run's windows")
    targets = np.zeros((n_windows, WINDOW, y.shape[1]), dtype=np.float32)
    mask = np.zeros((n_windows, WINDOW), dtype=bool)
    targets[w, k] = y
    mask[w, k] = True
    return targets, mask


@dataclass
class JointData:
    """Calibration windows of every training participant, in block order.

    Block k belongs to the k-th training participant. The pool members come first, in a fixed
    order, and the evaluation participant is last. Every participant has the same number of
    windows, and sample i of the epoch is window ``windows[i]`` of block ``block[i]``.
    """

    windows: np.ndarray        # (n,) window id in the feature arrays
    block: np.ndarray          # (n,) readout block of each sample
    targets: np.ndarray        # (n, 100, V) float32
    mask: np.ndarray           # (n, 100) bool

    @property
    def dropout_block(self) -> int:
        """The extra block that subject dropout routes windows to."""
        return int(self.block.max()) + 1


def assemble(participants: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> JointData:
    """Stack (window ids, targets, mask) of each training participant, evaluation participant last."""
    windows, block, targets, mask = [], [], [], []
    n_w = len(participants[0][0])
    for k, (w, t, m) in enumerate(participants):
        if len(w) != n_w:
            raise ValueError("every participant contributes the same number of windows")
        windows.append(np.asarray(w, dtype=np.int64))
        block.append(np.full(n_w, k, dtype=np.int64))
        targets.append(np.asarray(t, dtype=np.float32))
        mask.append(np.asarray(m, dtype=bool))
    return JointData(np.concatenate(windows), np.concatenate(block), np.concatenate(targets),
                     np.concatenate(mask))


def route(rng: np.random.Generator, blocks: np.ndarray, dropout_block: int) -> list[int]:
    """Readout block of each window of a batch: the dropout block with probability 0.1."""
    drop = rng.random(len(blocks)) < SUBJECT_DROPOUT
    return np.where(drop, dropout_block, blocks).astype(np.int64).tolist()


def dropout_patterns(rng: np.random.Generator, n: int) -> list[int]:
    """Modality-dropout pattern of each window of a batch. Bit i set means modality i is dropped."""
    drop = rng.random((n, len(MODALITIES))) < MODALITY_DROPOUT
    return (drop * (1 << np.arange(len(MODALITIES)))).sum(1).tolist()


# ----------------------------------------------------------------------------- initialization

def rank_init_reference(low_rank_weight: np.ndarray, readout_weights: np.ndarray,
                        readout_bias: np.ndarray, n_blocks: int, rank: int = RANK) -> dict:
    """NumPy reference of the released resize branch (``TribeExperiment._init_module``).

    The released checkpoint holds a 1,152-to-2,048 layer L (``low_rank_head.weight``, shape (2048,
    1152)) and readout weights R (``predictor.weights``, shape (blocks, 2048, 20484)) with bias. The
    branch takes the product P = L^T mean(R), shape (1152, 20484), and its thin SVD P = U S V^T. The
    shared projection becomes U[:, :r]^T, every readout block becomes diag(S[:r]) V[:, :r]^T, and
    every block's bias becomes the mean bias. The checkpoint's only readout is the one for unseen
    subjects, so every block starts from it. Singular vectors have arbitrary signs, so this
    reference matches the run's tensors up to sign and its product exactly.
    """
    lw = np.asarray(low_rank_weight, dtype=np.float64)
    rw = np.asarray(readout_weights, dtype=np.float64).mean(axis=0)
    u, s, vt = np.linalg.svd(lw.T @ rw, full_matrices=False)
    block = s[:rank, None] * vt[:rank]
    bias = np.asarray(readout_bias, dtype=np.float64).mean(axis=0)
    return {"projection": u[:, :rank].T, "blocks": np.repeat(block[None], n_blocks, axis=0),
            "bias": np.repeat(bias[None], n_blocks, axis=0)}


def load_released(checkpoint_dir: str | Path, verify: bool = True):
    """The released configuration and checkpoint from a local copy of ``facebook/tribev2``.

    The directory holds ``config.yaml`` and ``best.ckpt``, for example as downloaded by
    ``huggingface_hub.snapshot_download("facebook/tribev2")``.
    """
    import torch
    import yaml
    from exca import ConfDict

    import tribev2.main  # noqa: F401  registers the released models and transforms

    root = Path(checkpoint_dir)
    raw = (root / "best.ckpt").read_bytes()
    if verify and hashlib.sha256(raw).hexdigest() != RELEASED_CHECKPOINT_SHA256:
        raise RuntimeError("best.ckpt is not the checkpoint used for the paper")
    with open(root / "config.yaml") as f:
        released = ConfDict(yaml.load(f, Loader=yaml.UnsafeLoader))
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    return released, ckpt


def build_joint_model(checkpoint_dir: str | Path, n_subjects: int, verify: bool = True):
    """The rank-128 model before any gradient step, through the released resize branch.

    The configuration asks for a rank-128 head and ``n_subjects`` subjects. The released branch
    adds one block for subject dropout, so the model has n_subjects + 1 blocks, all equal. A small
    stand-in object supplies the attributes that ``_init_module`` reads, so no data pipeline is
    needed. The model is returned in eval mode, and the dropouts are applied explicitly in training.
    """
    import torch
    from neuraltrain.models import BaseModelConfig
    from tribev2.main import TribeExperiment

    released, ckpt = load_released(checkpoint_dir, verify)
    cfg = BaseModelConfig.model_validate(dict(released["brain_model_config"]))
    cfg.low_rank_head = RANK
    cfg.subject_layers.n_subjects = int(n_subjects)
    model = cfg.build(**ckpt["model_build_args"])
    ckpt_path = Path(checkpoint_dir) / "best.ckpt"
    stub_cfg = {"data.overlap_trs_val": 0, "data.stride_drop_incomplete": False,
                "data.subject_id.predefined_mapping": {"Vanessen2023/participant": 0}, "max_steps": 400}
    stub = SimpleNamespace(
        brain_model_config=cfg, optim=None,
        loss=SimpleNamespace(build=lambda: torch.nn.MSELoss(reduction="none")),
        metrics=[], resize_subject_layer=True, freeze_backbone=False, load_checkpoint=True,
        checkpoint_path=str(ckpt_path), adapt_from_pretrained=True, vertex_mask_path=None,
        model_dump=lambda: stub_cfg)
    stub._get_checkpoint_path = lambda: ckpt_path
    module = TribeExperiment._init_module(stub, model)
    return module.model.eval()


def count_parameters(model) -> dict:
    """Parameter counts of a built joint model, to compare with ``parameter_count``."""
    named = dict(model.named_parameters())
    shared = sum(p.numel() for n, p in named.items() if not n.startswith("predictor."))
    w, b = named["predictor.weights"], named["predictor.bias"]
    return {"shared_after_extractors": int(shared), "per_block": int(w[0].numel() + b[0].numel()),
            "blocks": int(w.shape[0]), "total": int(sum(p.numel() for p in named.values()))}


# ----------------------------------------------------------------------------- forward pass

def encode_backbone(model, features: Mapping, windows: Sequence[int], patterns: Sequence[int], device):
    """Transformer output (B, 200, 1152) of the given windows with the given dropout patterns.

    ``features[m]`` is (n_windows, L, D, 200), the cached extractor output of modality m. Each
    modality's layers and features are flattened, projected by ``model.projectors[m]``, and zeroed
    when its bit of the pattern is set. The projected blocks are concatenated and passed through
    ``model.transformer_forward``.
    """
    import torch

    w = torch.as_tensor(list(windows), device=device)
    pat = torch.as_tensor(list(patterns), device=device)
    parts = []
    for i, m in enumerate(MODALITIES):
        data = features[m][w].to(torch.float32)                                  # B, L, D, T
        data = data.reshape(data.shape[0], -1, data.shape[-1]).transpose(1, 2)   # B, T, L*D
        data = model.projectors[m](data)
        keep = (((pat >> i) & 1) == 0).to(data.dtype)[:, None, None]
        parts.append(data * keep)
    return model.transformer_forward(torch.cat(parts, dim=-1))


def forward(model, features: Mapping, windows, patterns, blocks, valid_index, device):
    """Prediction (B, 100, V) on the valid vertices from the given readout blocks."""
    import torch

    x = model.low_rank_head(encode_backbone(model, features, windows, patterns, device))   # B, 200, 128
    s = torch.as_tensor(list(blocks), device=device)
    out = model.pooler(model.predictor(x.transpose(1, 2), s))                            # B, 20484, 100
    return out[:, valid_index, :].transpose(1, 2)


# ----------------------------------------------------------------------------- training

def train_one_epoch(model, features: Mapping, data: JointData, seed: int, key: str, valid_mask: np.ndarray,
                    device, lr: float = LR) -> dict:
    """One epoch of the released recipe over every calibration window of every training participant.

    Random draws come from one generator, in this order: one permutation of all samples, then for
    each batch the modality-dropout draws and the subject-dropout draws. Batches take the next eight
    samples of the permutation, and the last partial batch is kept. The loss is the mean squared
    error over the retained rows of the batch and the valid vertices. There is no validation, no
    early stopping and no gradient clipping, and the final state is kept. The runs reported in the
    paper used the key "<participant>|joint|fold<k>" and seeds 33, 34 and 35.
    """
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device)
    # Eval mode: the released config has no transformer dropout; both dropouts are drawn below.
    model = model.to(device).eval()
    feats = {m: features[m].to(device) for m in MODALITIES}
    valid_index = torch.as_tensor(np.flatnonzero(valid_mask), device=device)
    targets = torch.as_tensor(data.targets)
    mask = torch.as_tensor(data.mask)
    rng = stream(seed, key)
    n = len(data.windows)
    total = math.ceil(n / BATCH)
    params = list(model.parameters())
    losses, lrs = [], []
    with torch.enable_grad():
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=PCT_START)
        order = [int(i) for i in rng.permutation(n)]
        for _ in range(total):
            local, order = order[:BATCH], order[BATCH:]
            patterns = dropout_patterns(rng, len(local))
            blocks = route(rng, data.block[local], data.dropout_block)
            pred = forward(model, feats, [int(data.windows[i]) for i in local], patterns, blocks,
                           valid_index, device)
            idx = torch.as_tensor(local)
            loss = ((pred - targets[idx].to(device)) ** 2)[mask[idx].to(device)].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            lrs.append(float(opt.param_groups[0]["lr"]))
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            if not math.isfinite(losses[-1]):
                break
        for p in params:
            p.requires_grad_(False)
    return {"steps": len(losses), "planned_steps": total, "loss": losses, "lr": lrs,
            "finite": all(math.isfinite(v) for v in losses) and len(losses) == total}


def predict_test(model, features: Mapping, test_windows: Sequence[int], gather: tuple[np.ndarray, np.ndarray],
                 block: int, valid_mask: np.ndarray, device) -> np.ndarray:
    """Test-run prediction from the participant's own readout block, every modality present.

    ``gather`` gives, for every test row in scoring order, its window id and its position within
    the window. Windows are passed in batches of eight.
    """
    import torch

    device = torch.device(device)
    model = model.to(device).eval()
    feats = {m: features[m].to(device) for m in MODALITIES}
    valid_index = torch.as_tensor(np.flatnonzero(valid_mask), device=device)
    per_window = {}
    with torch.no_grad():
        windows = list(test_windows)
        for lo in range(0, len(windows), BATCH):
            wb = windows[lo:lo + BATCH]
            out = forward(model, feats, wb, [0] * len(wb), [block] * len(wb), valid_index, device)
            for j, w in enumerate(wb):
                per_window[int(w)] = out[j].cpu().numpy()
    gid, pos = gather
    return np.stack([per_window[int(g)][int(k)] for g, k in zip(gid, pos)])


def weight_change(state: Mapping, init: Mapping, block: int) -> dict:
    """Relative change from the initial model of the weights outside the readout, of the whole
    readout, and of the participant's own block (norm of the change over norm of the start)."""
    import torch

    def rel(keys):
        num = sum(float(((state[k].float().cpu() - init[k].float().cpu()) ** 2).sum()) for k in keys)
        den = sum(float((init[k].float().cpu() ** 2).sum()) for k in keys)
        return (num / den) ** 0.5 if den > 0 else 0.0

    floats = [k for k, v in init.items() if torch.is_floating_point(v)]
    head = [k for k in HEAD_KEYS if k in init]
    w = state["predictor.weights"][block].float().cpu()
    w0 = init["predictor.weights"][block].float().cpu()
    return {"outside_readout": rel([k for k in floats if k not in HEAD_KEYS]), "readout": rel(head),
            "own_block": float((w - w0).norm() / w0.norm())}


def train_and_predict(checkpoint_dir: str | Path, features: Mapping, data: JointData, seeds: Sequence[int],
                      key: str, test_windows, gather, valid_mask: np.ndarray, device) -> dict:
    """One model per seed for one evaluation participant, each from the same initial state.

    The evaluation participant owns the last training block. Returns the test prediction of each
    seed with its training record.
    """
    import torch

    n_subjects = int(data.block.max()) + 1
    model = build_joint_model(checkpoint_dir, n_subjects).to(torch.device(device))
    init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    own = n_subjects - 1
    out = {}
    for seed in seeds:
        model.load_state_dict(init, strict=True)
        rec = train_one_epoch(model, features, data, seed, key, valid_mask, device)
        if not rec["finite"]:
            raise RuntimeError("a non-finite loss or a short epoch")
        pred = predict_test(model, features, test_windows, gather, own, valid_mask, device)
        out[int(seed)] = {"prediction": pred, "record": rec,
                          "weight_change": weight_change(model.state_dict(), init, own)}
    return out


# ----------------------------------------------------------------------------- command line

def main() -> int:
    ap = argparse.ArgumentParser(description="Parameter counts of joint fine-tuning.")
    ap.add_argument("--blocks", type=int, default=143, help="readout blocks (training participants + 1)")
    ap.add_argument("--checkpoint", default=None,
                    help="local copy of facebook/tribev2, to build the model and count its parameters")
    args = ap.parse_args()
    print({"arithmetic": parameter_count(args.blocks)})
    if args.checkpoint:
        print({"built": count_parameters(build_joint_model(args.checkpoint, args.blocks - 1))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
