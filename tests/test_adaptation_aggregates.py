"""The released aggregates are the files the manuscript was checked against, and hold no participant data.

``results/aggregates/SHA256SUMS`` pins every aggregate. A file that drifts from its pin would let the
audit pass against numbers other than the released ones. The content checks below repeat the
invariants that tie the scored analyses together (verdicts, cohort sizes, reproductions).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
AGGREGATES = REPO / "results" / "aggregates"
ADAPTATION = AGGREGATES / "adaptation"


def _pins() -> dict[str, str]:
    pins = {}
    for line in (AGGREGATES / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        pins[name.strip()] = digest
    return pins


def _load(name: str) -> dict:
    return json.loads((ADAPTATION / name).read_text(encoding="utf-8"))


def test_every_aggregate_is_pinned():
    present = {p.relative_to(AGGREGATES).as_posix() for pattern in ("*.json", "*.npz")
               for p in AGGREGATES.rglob(pattern)}
    assert set(_pins()) == present


@pytest.mark.parametrize("name", sorted(_pins()))
def test_aggregate_matches_its_pin(name: str):
    assert hashlib.sha256((AGGREGATES / name).read_bytes()).hexdigest() == _pins()[name]


def test_aggregates_are_aggregate_only():
    """No file may carry a participant label or a participant-level array."""
    for path in AGGREGATES.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        # HCP labels are six-digit integers. Hashes, the digits of floats and the ridge penalty
        # 100000 (a key of the penalty tables) are not labels.
        bare = re.sub(r"[0-9a-f]{64}", "", text)
        assert not re.search(r"(?<![\d.])(?!100000(?![\d.]))\d{6}(?![\d.])", bare), path.name
        assert not re.search(r"sub-\d", text), path.name
        payload = json.loads(text)
        if "aggregate_only" in payload:
            assert payload["aggregate_only"] is True, path.name


def test_the_spacetop_replication_is_the_scored_one():
    payload = _load("spacetop_replication.json")
    assert payload["aggregate_only"] is True
    assert payload["n_scored"] == 79
    assert payload["primary"]["verdict"] == "replicated"
    assert payload["secondary_descriptive"]["unregressed_primary"]["agrees_with_primary"] is True


def test_the_fine_tuning_confirmation_is_the_scored_one():
    payload = _load("ft_confirmation.json")
    assert payload["aggregate_only"] is True
    assert payload["n_scored"] == 79
    assert payload["winner"] == "lora8@3e-03"
    assert payload["primary"]["contrast"] == "primary policy minus frozen at 2,907 s"


def test_the_isc_reference_reproduced_the_existing_scores():
    """The reference package recomputed the ridge personalization levels of both cohorts."""
    ref = _load("group_reference.json")
    conf = _load("personal_correction_confirmation.json")
    rep = _load("spacetop_replication.json")
    assert ref["aggregate_only"] is True and ref["receipts_pass"] is True
    assert abs(ref["hcp"]["levels"]["S_B2"]["m34"] - conf["secondary_specificity"]["own_m34_mean"]) < 1e-12
    assert abs(ref["spacetop"]["levels"]["S_C1418"]["mean"] - rep["levels"]["regressed"]["C1418"]) < 1e-12


def test_the_cortical_maps_belong_together():
    summary = _load("cortical_maps_summary.json")
    assert summary["aggregate_only"] is True and summary["receipts"]["pass"] is True
    assert summary["maps_npz_sha256"] == _pins()["adaptation/cortical_maps.npz"]
    assert summary["n_averaged"] == {"hcp": 30, "spacetop": 79}


def test_the_cortical_maps_hold_only_group_maps():
    """The maps file holds the valid-vertex mask and ten group maps of 18,954 vertices."""
    names = {"valid_mask", *(f"{c}_{k}" for c in ("hcp", "spacetop")
                             for k in ("frozen", "shared", "gain", "isc", "gain_positive"))}
    with np.load(ADAPTATION / "cortical_maps.npz", allow_pickle=False) as f:
        assert set(f.files) == names
        mask = f["valid_mask"]
        assert mask.dtype == bool and mask.size == 20484 and int(mask.sum()) == 18954
        assert (int(mask[:10242].sum()), int(mask[10242:].sum())) == (9464, 9490)
        for k in names - {"valid_mask"}:
            assert f[k].shape == (18954,) and f[k].dtype == np.float32 and np.isfinite(f[k]).all(), k


def test_the_full_cohort_hcp_evaluation():
    payload = _load("hcp_full_cohort.json")
    assert payload["aggregate_only"] is True
    assert payload["n_scored"] == 174
    assert payload["n_families"] == 89
    assert payload["n_heldout_failed"] == 0
    assert payload["maps_npz_sha256"] == _pins()["adaptation/hcp_full_cohort_maps.npz"]
    with np.load(ADAPTATION / "hcp_full_cohort_maps.npz", allow_pickle=False) as f:
        assert int(f["valid_mask"].sum()) == 18954
        for k in set(f.files) - {"valid_mask"}:
            assert f[k].shape == (18954,), k


def test_the_full_cohort_learning_curves_and_spatial_maps():
    hcp, st = _load("option_b_hcp.json"), _load("option_b_spacetop.json")
    rec, fit = _load("option_b_receipts.json"), _load("option_b_fit.json")
    for payload in (hcp, st, rec, fit):
        assert payload["aggregate_only"] is True
    assert hcp["n_participants"] == 174 and hcp["n_families"] == 89
    assert st["n_participants"] == 79
    assert rec["pass"] is True
    assert hcp["fit_record_sha256"] == fit["fit_record_sha256"]
    assert hcp["reproduction"]["hcp_174_max_abs_diff"] < 1e-12
    assert hcp["reproduction"]["hcp_30_frontier_max_abs_diff"] < 1e-12
    assert hcp["reproduction"]["hcp_30_spatial_max_abs_diff"] < 1e-12
    assert st["reproduction"]["spacetop_79_max_abs_diff"] < 1e-12


def test_the_joint_model_size_record():
    probe = _load("joint_finetuning_probe.json")["receipt6_probe"]
    assert probe["n_trainable"] == 510890189 and probe["subject_rows"] == 143
