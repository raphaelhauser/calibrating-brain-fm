"""Spatial personalization: searchlight orthogonal Procrustes from a participant to the group.

For each participant, an orthogonal Procrustes transform is estimated in a 20-mm searchlight centered
on every valid vertex, from the participant's calibration response (the profile) to the group
response over the same rows (the template), both z-scored across time. Reflections are allowed and
scaling is not. A ridge of 1e-10 in the polar solution makes directions that the data leave
undetermined default to the identity. The searchlight transforms are summed into one sparse
18,954 x 18,954 mapping R without normalization by coverage, as in searchlight hyperalignment, and
the shared prediction S (in the group's space) is moved into the participant's cortex as S R^T.
The method has no free parameter.

In Spacetop, vertices with zero variance in the calibration rows of either the profile or the
template are excluded from each searchlight's solve, so they cannot couple into active neighbors.
Their rows and columns of the local block stay the identity, and a searchlight with fewer than two
active vertices is the identity. Scoring keeps all 18,954 valid vertices.

Searchlights. The fitted mappings used a precomputed index with one searchlight per valid vertex
(18,954 searchlights of 43 to 296 valid vertices, median 155). ``build_searchlights`` reconstructs
it: on the fsaverage5 midthickness surface (the mean of the white and pial surfaces), the members of
a searchlight are the valid vertices of the same hemisphere whose shortest path along mesh edges
from the center is at most 20 mm, with paths allowed through the medial wall. This definition
reproduces the recorded minimum, median and maximum sizes exactly. The reconstruction has
3,021,450 members in all. It has been matched to the original index on these size statistics, not
member by member.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

#: Ridge in the polar solution, relative to the Frobenius norm of the cross-product.
PROCRUSTES_RIDGE = 1e-10
#: Searchlight radius in millimeters, fixed in advance.
RADIUS_MM = 20.0


# ----------------------------------------------------------------------------- searchlights

@dataclass
class Searchlights:
    """One member list per searchlight, as indices into the valid vertices (0 to n_valid - 1)."""

    members: list[np.ndarray]
    n_valid: int

    @property
    def n_searchlights(self) -> int:
        return len(self.members)

    def coverage(self) -> np.ndarray:
        """Number of searchlights containing each valid vertex."""
        return np.bincount(np.concatenate(self.members), minlength=self.n_valid)

    def sizes(self) -> np.ndarray:
        return np.array([m.size for m in self.members])


def mesh_graph(coords: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    """Symmetric sparse graph of mesh edges weighted by Euclidean edge length (mm)."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    w = np.linalg.norm(coords[e[:, 0]] - coords[e[:, 1]], axis=1)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(coords), len(coords))).tocsr()
    return g.maximum(g.T)


def build_searchlights(hemispheres, valid_mask: np.ndarray, radius: float = RADIUS_MM) -> Searchlights:
    """Geodesic searchlights centered on every valid vertex.

    ``hemispheres`` is a sequence of (white_coords, pial_coords, faces), left first, as in the
    fsaverage5 surfaces. ``valid_mask`` is the (20,484,) mask over the concatenated hemispheres.
    Distances are shortest paths along mesh edges of the midthickness surface over the whole
    hemisphere, and members are restricted to valid vertices.
    """
    valid_mask = np.asarray(valid_mask, dtype=bool)
    valid_index = np.full(valid_mask.size, -1, dtype=np.int64)
    valid_index[valid_mask] = np.arange(int(valid_mask.sum()))
    members, offset = [], 0
    for white, pial, faces in hemispheres:
        mid = (np.asarray(white, dtype=np.float64) + np.asarray(pial, dtype=np.float64)) / 2
        n = len(mid)
        mask_h = valid_mask[offset:offset + n]
        centers = np.flatnonzero(mask_h)
        dist = dijkstra(mesh_graph(mid, faces), directed=False, indices=centers, limit=radius)
        reach = np.isfinite(dist) & (dist <= radius) & mask_h[None, :]
        for row in reach:
            members.append(valid_index[offset + np.flatnonzero(row)])
        offset += n
    return Searchlights(members, int(valid_mask.sum()))


def fsaverage5_searchlights(valid_mask: np.ndarray, radius: float = RADIUS_MM) -> Searchlights:
    """``build_searchlights`` on the fsaverage5 surfaces shipped with nilearn (needs nilearn)."""
    import nibabel as nib  # noqa: PLC0415
    from nilearn import datasets  # noqa: PLC0415

    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    hemis = []
    for side in ("left", "right"):
        white = nib.load(fs[f"white_{side}"])
        pial = nib.load(fs[f"pial_{side}"])
        hemis.append((white.darrays[0].data, pial.darrays[0].data, white.darrays[1].data))
    return build_searchlights(hemis, valid_mask, radius)


# ----------------------------------------------------------------------------- Procrustes

def polar(m: np.ndarray, ridge: float = PROCRUSTES_RIDGE) -> np.ndarray:
    """Orthogonal polar factor U V^T of m + ridge ||m||_F I.

    For m = A^T B this is the orthogonal Q minimizing ||A Q - B||_F. The small ridge makes
    directions with no data default to the identity.
    """
    if ridge > 0:
        m = m + (ridge * float(np.linalg.norm(m))) * np.eye(m.shape[0])
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    return u @ vt


def normalize_columns_masked(c: np.ndarray, min_sd: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Z-score each column over rows. Returns (normalized, active), with constant columns set to 0."""
    c = np.asarray(c, dtype=np.float64)
    if not np.all(np.isfinite(c)):
        raise FloatingPointError("non-finite values in the profile or template")
    centered = c - c.mean(axis=0, keepdims=True)
    sd = centered.std(axis=0)
    active = sd > min_sd
    out = np.zeros_like(centered)
    out[:, active] = centered[:, active] / sd[active]
    return out, active


def fit_mapping(profile: np.ndarray, template: np.ndarray, searchlights: Searchlights,
                ridge: float = PROCRUSTES_RIDGE) -> tuple[sp.csr_matrix, dict]:
    """The participant's mapping R from calibration rows only.

    Input: profile (T, V) participant response and template (T, V) group response on the same
    calibration rows, V valid vertices. Output: R (V, V) sparse, the sum over searchlights of each
    local block Q_j placed at the searchlight's members, and counts of usable vertices.
    A vertex is usable when it varies in both inputs. Each Q_j starts as the identity, and its
    usable-by-usable part is replaced by polar(A_j^T B_j), so with every vertex usable this is plain
    searchlight Procrustes.
    """
    a, a_ok = normalize_columns_masked(profile)
    b, b_ok = normalize_columns_masked(template)
    usable = a_ok & b_ok
    rows, cols, data = [], [], []
    for m in searchlights.members:
        k = m.size
        act = np.flatnonzero(usable[m])
        q = np.eye(k)
        if act.size >= 2:
            ma = m[act]
            q[np.ix_(act, act)] = polar(a[:, ma].T @ b[:, ma], ridge)
        rows.append(np.repeat(m, k))
        cols.append(np.tile(m, k))
        data.append(q.ravel())
    v = searchlights.n_valid
    r = sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(v, v)).tocsr()
    r.sum_duplicates()
    return r, {"n_usable": int(usable.sum()), "n_profile_constant": int((~a_ok).sum()),
               "n_template_constant": int((~b_ok).sum())}


def to_common(x: np.ndarray, mapping: sp.csr_matrix) -> np.ndarray:
    """A participant-space response moved into the group's space: X R."""
    return np.asarray(mapping.T @ np.asarray(x, dtype=np.float64).T).T


def apply_map(prediction: np.ndarray, mapping: sp.csr_matrix) -> np.ndarray:
    """A group-space prediction (the shared prediction) moved into the participant's cortex: S R^T."""
    return np.asarray(mapping @ np.asarray(prediction, dtype=np.float64).T).T


# ----------------------------------------------------------------------------- smoothness

def valid_edges(faces_by_hemisphere, valid_mask: np.ndarray) -> np.ndarray:
    """Unique mesh edges whose two ends are valid, as pairs of valid-vertex indices."""
    valid_mask = np.asarray(valid_mask, dtype=bool)
    index = np.full(valid_mask.size, -1, dtype=np.int64)
    index[valid_mask] = np.arange(int(valid_mask.sum()))
    edges, offset = [], 0
    for faces, n_vertices in faces_by_hemisphere:
        f = np.asarray(faces, dtype=np.int64) + offset
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        e = np.unique(e, axis=0)
        e = e[valid_mask[e[:, 0]] & valid_mask[e[:, 1]]]
        edges.append(index[e])
        offset += n_vertices
    return np.vstack(edges)


def adjacent_vertex_similarity(prediction: np.ndarray, edges: np.ndarray) -> float:
    """Mean correlation over time between the predicted time series of adjacent valid vertices.

    Edges touching a zero-variance column are left out, which matters only for Spacetop, where
    constant vertices exist. Spatial personalization mixes neighbors by construction, so this
    describes how much smoother its predictions are than ridge personalization's.
    """
    z, active = normalize_columns_masked(prediction)
    e = np.asarray(edges, dtype=np.int64)
    e = e[active[e[:, 0]] & active[e[:, 1]]]
    if e.size == 0:
        raise ValueError("no active adjacent edges")
    return float(np.mean(np.einsum("te,te->e", z[:, e[:, 0]], z[:, e[:, 1]]) / z.shape[0]))
