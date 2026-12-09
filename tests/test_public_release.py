"""Fast checks of the public release: code compiles, no private detail leaks, the spatial method works.

The leak scan covers every text file of the repository. JSON files are scanned in their string
values, because some schema keys of the aggregates are internal stage names that the audit reads.
"""

from __future__ import annotations

import json
import py_compile
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from methods import common
from methods import spatial_personalization as spm

REPO = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".tex", ".bib", ".json", ".cff", ".toml", ".txt", ""}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}

#: Generic signs of a private path, a cluster job, AI attribution or an internal stage label.
#: Character classes keep the patterns from matching this file itself.
LEAKS = re.compile(
    r"/User[s]/|/hom[e]/|/scratc[h]|\$SCRATC[H]|generat(?:ed)? with|"
    r"\bE[1346]\b|\bW1\b|option[ ~]b\b|slur[m]|sbatc[h]|PROTOCOL\.md|"
    r"c_selection_publi[c]|lower_rank_sensitivit[y]|symmetric_centring_baselin[e]|"
    r"\bS \+ B[2]\b|\bR1\.[89]\b|confirm_b[2]",
    re.IGNORECASE,
)
#: Six-digit numbers that are powers of ten are ridge penalties (10^5), not participant labels.
PARTICIPANT_LABEL = re.compile(r"(?<![\d.])(?!100000(?![\d.]))\d{6}(?![\d.])")


def _files() -> list[Path]:
    git = shutil.which("git")
    if git and (REPO / ".git").exists():
        out = subprocess.run([git, "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True)
        return [REPO / line for line in out.stdout.splitlines()]
    return [p for p in REPO.rglob("*") if p.is_file() and not SKIP_DIRS & set(p.relative_to(REPO).parts)]


def _strings(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str):
        yield node


def test_every_python_file_compiles(tmp_path):
    for path in _files():
        if path.suffix == ".py":
            py_compile.compile(str(path), cfile=str(tmp_path / "x.pyc"), doraise=True)


def test_no_private_detail_in_any_text_file():
    hits = []
    for path in _files():
        if path.suffix not in TEXT_SUFFIXES or path.name in {"SHA256SUMS"}:
            continue
        text = path.read_text(encoding="utf-8")
        chunks = list(_strings(json.loads(text))) if path.suffix == ".json" else [text]
        for chunk in chunks:
            for m in LEAKS.finditer(chunk):
                hits.append(f"{path.relative_to(REPO)}: {m.group(0)!r}")
    assert not hits, hits


def test_no_participant_identifier_in_methods_or_aggregates():
    for path in _files():
        rel = path.relative_to(REPO).parts
        if rel[0] not in {"methods", "results"} or path.suffix not in {".py", ".json", ".md"}:
            continue
        text = re.sub(r"[0-9a-f]{64}", "", path.read_text(encoding="utf-8"))
        assert not PARTICIPANT_LABEL.search(text), path
        assert not re.search(r"sub-\d", text), path


def test_no_system_or_cache_files_tracked():
    for path in _files():
        parts = set(path.relative_to(REPO).parts)
        assert path.name != ".DS_Store" and not parts & {"__pycache__", ".pytest_cache"}, path


# ----------------------------------------------------------------------------- folds

def _fold_table(sizes: list[int]) -> tuple[dict[str, int], dict[str, str]]:
    """One family unit per participant, with the given number of participants in folds 1 to 5."""
    folds = {f"p{k}-{i}": k for k, n in enumerate(sizes, start=1) for i in range(n)}
    return folds, {p: f"family-{p}" for p in folds}


def test_released_hcp_fold_sizes_pass_the_fold_check():
    common.check_family_folds(*_fold_table([36, 35, 35, 33, 35]))


def test_fold_check_rejects_a_split_family_and_an_empty_fold():
    folds, families = _fold_table([36, 35, 35, 33, 35])
    families["p2-0"] = families["p1-0"]
    with pytest.raises(ValueError, match="split"):
        common.check_family_folds(folds, families)
    with pytest.raises(ValueError, match="unbalanced"):
        common.check_family_folds(*_fold_table([2, 2, 2, 2, 0]))


# ----------------------------------------------------------------------------- spatial method

def _random(t: int, v: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((t, v))


def _overlapping(v: int, width: int) -> spm.Searchlights:
    """Searchlights of ``width`` consecutive vertices centered on each vertex of a line."""
    half = width // 2
    return spm.Searchlights([np.arange(max(0, j - half), min(v, j + half + 1)) for j in range(v)], v)


def test_aligning_the_group_to_itself_is_the_identity_up_to_coverage():
    g = _random(200, 30, 0)
    sl = _overlapping(30, 7)
    r, info = spm.fit_mapping(g, g, sl)
    dense = r.toarray()
    assert info["n_usable"] == 30
    assert np.allclose(np.diag(dense), sl.coverage(), atol=1e-8)
    assert np.abs(dense - np.diag(np.diag(dense))).max() < 1e-8
    s = _random(50, 30, 1)
    mapped = spm.apply_map(s, r)
    assert np.allclose(mapped / sl.coverage(), s)


def test_a_permuted_layout_is_recovered():
    """The participant's cortex holds the group's response with vertices permuted."""
    v = 12
    template = _random(300, v, 2)
    perm = np.random.default_rng(3).permutation(v)
    profile = template[:, perm]          # participant vertex i shows group vertex perm[i]
    sl = spm.Searchlights([np.arange(v)], v)
    r, _ = spm.fit_mapping(profile, template, sl)
    # Moving the profile into the group's space restores the template.
    z = lambda x: (x - x.mean(0)) / x.std(0)  # noqa: E731
    assert np.allclose(spm.to_common(z(profile), r), z(template), atol=1e-8)
    # The transpose moves a group-space prediction into the participant's layout.
    s = _random(40, v, 4)
    assert np.allclose(spm.apply_map(s, r), s[:, perm], atol=1e-8)


def test_constant_vertices_are_masked_and_fall_back_to_the_identity():
    v = 10
    template = _random(200, v, 5)
    profile = template[:, ::-1].copy()
    profile[:, 3] = 1.0                  # a constant vertex, as in the Spacetop surface output
    sl = spm.Searchlights([np.arange(v), np.array([2, 3]), np.array([3])], v)
    r, info = spm.fit_mapping(profile, template, sl)
    dense = r.toarray()
    assert info == {"n_usable": 9, "n_profile_constant": 1, "n_template_constant": 0}
    # The constant vertex couples to nothing and keeps a unit weight from each searchlight.
    assert np.all(np.delete(dense[3], 3) == 0) and np.all(np.delete(dense[:, 3], 3) == 0)
    assert dense[3, 3] == 3.0
    # Expected: the full searchlight solved over its nine active vertices, plus two identity
    # blocks for the searchlights with fewer than two active vertices.
    active = np.delete(np.arange(v), 3)
    za = (profile - profile.mean(0))[:, active] / profile[:, active].std(0)
    zb = (template - template.mean(0))[:, active] / template[:, active].std(0)
    expected = np.eye(v)
    expected[np.ix_(active, active)] = spm.polar(za.T @ zb)
    expected[2, 2] += 1.0
    expected[3, 3] += 2.0
    assert np.allclose(dense, expected, atol=1e-12)


def test_masked_and_plain_solutions_agree_when_every_vertex_varies():
    a, b = _random(150, 9, 6), _random(150, 9, 7)
    sl = _overlapping(9, 5)
    r, _ = spm.fit_mapping(a, b, sl)
    za = (a - a.mean(0)) / a.std(0)
    zb = (b - b.mean(0)) / b.std(0)
    plain = np.zeros((9, 9))
    for m in sl.members:
        plain[np.ix_(m, m)] += spm.polar(za[:, m].T @ zb[:, m])
    assert np.allclose(r.toarray(), plain, atol=1e-12)


def test_geodesic_searchlights_follow_mesh_paths_and_keep_only_valid_members():
    """A 5 x 5 grid with 10-mm spacing, triangulated, one invalid vertex at the center."""
    n = 5
    xy = np.array([(i * 10.0, j * 10.0, 0.0) for i in range(n) for j in range(n)])
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, i * n + j + 1, (i + 1) * n + j + 1
            faces += [(a, b, c), (b, d, c)]
    faces = np.array(faces)
    valid = np.ones(n * n, dtype=bool)
    valid[12] = False                    # the center vertex, like the medial wall
    sl = spm.build_searchlights([(xy, xy, faces)], valid, radius=20.0)
    index = np.cumsum(valid) - 1         # mesh vertex -> valid-vertex index
    members = set(sl.members[index[11]].tolist())   # searchlight of vertex (2, 1)
    # (2, 3) is 20 mm away only through the invalid center, so the path may cross it.
    assert index[13] in members
    # Members are valid vertices: the four axis neighbours of (2, 1) except the center, itself,
    # and the vertices at most 20 mm away along edges.
    assert {index[6], index[16], index[10], index[11]} <= members
    assert len(sl.members) == int(valid.sum()) == 24
    assert all(m.max() < 24 for m in sl.members)


def test_adjacent_vertex_similarity_ignores_constant_columns():
    p = _random(100, 4, 8)
    p[:, 1] = p[:, 0]
    p[:, 3] = 0.0
    edges = np.array([[0, 1], [2, 3]])
    assert spm.adjacent_vertex_similarity(p, edges) == pytest.approx(1.0)
