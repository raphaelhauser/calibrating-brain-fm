"""Cortical-map figures of the adaptation manuscript, from the participant-free group maps only.

    make maps       (needs nilearn; or directly:)
    python analysis/maps_figures.py --extension results/aggregates --figures output/figures

Figure 4: full-cohort HCP (174 participants, 89 family units, family-equal) alongside Spacetop
(79 participants) on matched color scales across cohorts within each quantity (ridge
personalization accuracy, intersubject correlation and personal gain over the shared readout), plus
a quantitative summary panel of descriptive vertex correlations with ISC.
Supplementary figures: full four-view maps for the 174-participant HCP cohort
(`supplementary_maps_hcp_full`) and Spacetop (`supplementary_maps_spacetop`) on the same scales.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from nilearn import datasets, plotting  # noqa: E402

N_MESH, N_VERTICES, HEMISPHERE_VALID = 20484, 18954, (9464, 9490)
MAP_KEYS = ("frozen", "shared", "gain", "isc", "gain_positive")
NAMES = {"valid_mask", *(f"{c}_{k}" for c in ("hcp", "spacetop") for k in MAP_KEYS)}
FULL_HCP_NAMES = {"valid_mask", "frozen", "shared", "gain", "isc", "frac_positive_families", "frac_positive_participants"}
VIEWS = (("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial"))
ROWS = (("frozen", "a", "Ridge personalization accuracy"),
        ("isc", "b", "Intersubject correlation (ISC)"),
        ("gain", "c", "Personal gain over shared readout"))
VIEW_NAMES = ("left, lateral", "left, medial", "right, lateral", "right, medial")
UNITS = {"frozen": "correlation", "isc": "correlation", "gain": "difference"}
INK, MUTED, RULE = "#111111", "#555555", "#c8c8c8"
HCP_COLOR, SPACETOP_COLOR, SPACETOP_FILL = "#4d4d4d", "#4d4d4d", "#dcdcdc"


def load_maps(path: Path, expected_names: set[str]) -> dict:
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    mask = arrays.get("valid_mask")
    if set(arrays) != expected_names or mask is None or mask.dtype != bool or mask.size != N_MESH \
            or (int(mask[:N_MESH // 2].sum()), int(mask[N_MESH // 2:].sum())) != HEMISPHERE_VALID:
        raise SystemExit(f"STOP: {path} does not match expected group-map keys/mask")
    return arrays


def on_mesh(values: np.ndarray, mask: np.ndarray) -> dict:
    """A group map on the 20,484 fsaverage5 vertices, medial wall empty, left half first."""
    full = np.full(N_MESH, np.nan)
    full[mask] = values
    return {"left": full[:N_MESH // 2], "right": full[N_MESH // 2:]}


def matched_scales(hcp_full: dict, st_maps: dict) -> dict:
    """Matched scales across full HCP (174) and Spacetop (79): accuracy and ISC from 0 to the
    common 99th percentile across cohorts; gain symmetric at the 99th percentile of |gain|."""
    acc_max = float(max(np.quantile(hcp_full["isc"], 0.99), np.quantile(st_maps["spacetop_isc"], 0.99)))
    gain_max = float(np.quantile(np.abs(np.concatenate([hcp_full["gain"], st_maps["spacetop_gain"]])), 0.99))
    return {
        "frozen": ("viridis", 0.0, acc_max),
        "isc": ("viridis", 0.0, acc_max),
        "gain": ("RdBu_r", -gain_max, gain_max),
    }


def _add_colorbar(fig, cmap: str, vmin: float, vmax: float, cax, key: str) -> None:
    cb = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap=cmap), cax=cax, extend="both")
    cb.set_label(UNITS[key], fontsize=6.5, labelpad=2)
    cb.ax.yaxis.set_label_position("left")
    cb.ax.tick_params(labelsize=6.5)
    ticks = (-0.02, 0.0, 0.02) if key == "gain" else tuple(t for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5) if t <= vmax + 1e-9)
    cb.set_ticks(ticks)
    cb.set_ticklabels([("0" if t == 0 else f"{t:.2f}".rstrip("0").rstrip(".")).replace("-", "\u2212") for t in ticks])


def figure_four_view(arrays: dict, pfx: str, out: Path, name: str, sc: dict) -> None:
    """Four-view cortical surface figure for a single cohort on shared cohort-matched scales."""
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    fig = plt.figure(figsize=(7.2, 4.6))
    for i, (key, letter, title) in enumerate(ROWS):
        arr_key = key if pfx == "" else f"{pfx}_{key}"
        values = on_mesh(arrays[arr_key].astype(np.float64), arrays["valid_mask"])
        cmap, vmin, vmax = sc[key]
        for j, (hemi, view) in enumerate(VIEWS):
            ax = fig.add_subplot(len(ROWS), len(VIEWS), i * len(VIEWS) + j + 1, projection="3d")
            plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], values[hemi], hemi=hemi, view=view,
                                        bg_map=fs[f"sulc_{hemi}"], cmap=cmap, vmin=vmin, vmax=vmax,
                                        symmetric_cbar=key == "gain", threshold=None, colorbar=False,
                                        axes=ax, figure=fig)
            for c in ax.collections:
                c.set_rasterized(True)
            if j == 0:
                ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", fontsize=8)
        top = 1 - (i + 0.78) / len(ROWS) * 0.94 - 0.02
        cax = fig.add_axes([0.925, top, 0.012, 0.13])
        _add_colorbar(fig, cmap, vmin, vmax, cax, key)
    for j, name_ in enumerate(VIEW_NAMES):
        fig.text(0.01 + (j + 0.5) * 0.90 / len(VIEWS), 0.012, name_, ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.91, top=0.95, bottom=0.05, wspace=0.0, hspace=0.12)
    for ext in (".pdf", ".png"):
        fig.savefig(out / f"{name}{ext}", dpi=300)
    plt.close(fig)


def figure4_side_by_side(hcp_full: dict, st_maps: dict, hcp_summary: dict, st_summary: dict,
                         out: Path, sc: dict) -> None:
    """Main-text Figure 4: full HCP (174) beside Spacetop (79) on matched scales + panel d summary."""
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    fig = plt.figure(figsize=(7.2, 5.85))

    # Top: 3 rows x 4 columns (HCP L/R lateral, Spacetop L/R lateral)
    cols = (
        (hcp_full, "", "left", "lateral"),
        (hcp_full, "", "right", "lateral"),
        (st_maps, "spacetop", "left", "lateral"),
        (st_maps, "spacetop", "right", "lateral"),
    )
    row_y0 = (0.68, 0.45, 0.22)
    row_h = 0.195
    col_x0 = (0.01, 0.23, 0.46, 0.68)
    col_w = 0.215

    # Cohort headers
    fig.text(0.225, 0.978, "HCP 7T (174 participants, 89 families)", ha="center", va="top",
             fontsize=7.8, fontweight="bold", color=INK)
    fig.text(0.675, 0.978, "Spacetop 3T (79 participants)", ha="center", va="top",
             fontsize=7.8, fontweight="bold", color=INK)
    for x, view_lbl in zip(col_x0, ("left lateral", "right lateral", "left lateral", "right lateral")):
        fig.text(x + col_w / 2, 0.950, view_lbl, ha="center", va="top", fontsize=6.5, color=MUTED)

    for i, (key, letter, title) in enumerate(ROWS):
        cmap, vmin, vmax = sc[key]
        fig.text(0.01, row_y0[i] + row_h + 0.004, f"$\\bf{{{letter}}}$  {title}",
                 ha="left", va="bottom", fontsize=7.8, color=INK)
        for j, (arr_dict, pfx, hemi, view) in enumerate(cols):
            arr_key = key if pfx == "" else f"{pfx}_{key}"
            values = on_mesh(arr_dict[arr_key].astype(np.float64), arr_dict["valid_mask"])
            ax = fig.add_axes([col_x0[j], row_y0[i], col_w, row_h], projection="3d")
            plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], values[hemi], hemi=hemi, view=view,
                                        bg_map=fs[f"sulc_{hemi}"], cmap=cmap, vmin=vmin, vmax=vmax,
                                        symmetric_cbar=key == "gain", threshold=None, colorbar=False,
                                        axes=ax, figure=fig)
            for c in ax.collections:
                c.set_rasterized(True)
        cax = fig.add_axes([0.922, row_y0[i] + 0.032, 0.013, 0.125])
        _add_colorbar(fig, cmap, vmin, vmax, cax, key)

    # Bottom Panel d: descriptive spatial correlations across 18,954 vertices
    hcp_r_acc = float(hcp_summary["r_frozen_vs_isc"])
    hcp_r_gain = float(hcp_summary["r_gain_vs_isc"])
    st_r_acc = float(st_summary["corr_frozen_isc"])
    st_r_gain = float(st_summary["corr_gain_isc"])

    ax_d = fig.add_axes([0.30, 0.068, 0.56, 0.105])
    for side in ("top", "right"):
        ax_d.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_d.spines[side].set_color(RULE)

    ys = (1.0, 0.0)
    bar_h = 0.30
    vals = (
        ("Ridge accuracy vs. ISC", hcp_r_acc, st_r_acc),
        ("Personalization gain vs. ISC", hcp_r_gain, st_r_gain),
    )
    for y, (_, vh, vs) in zip(ys, vals):
        ax_d.barh(y + bar_h / 2 + 0.02, vh, height=bar_h, color=HCP_COLOR, edgecolor="none")
        ax_d.barh(y - bar_h / 2 - 0.02, vs, height=bar_h, color=SPACETOP_FILL, edgecolor=SPACETOP_COLOR, linewidth=0.8)
        ax_d.text(vh + 0.015, y + bar_h / 2 + 0.02, f"{vh:.2f}", va="center", ha="left", fontsize=6.6, color=INK)
        ax_d.text(vs + 0.015, y - bar_h / 2 - 0.02, f"{vs:.2f}", va="center", ha="left", fontsize=6.6, color=INK)

    ax_d.set_yticks(ys)
    ax_d.set_yticklabels([v[0] for v in vals], fontsize=7.0, color=INK)
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_xlim(0.0, 1.08)
    ax_d.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_d.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=6.5, color=INK)
    ax_d.set_xlabel("descriptive Pearson correlation across 18,954 vertices", fontsize=6.8, color=INK)
    ax_d.set_ylim(-0.55, 1.55)
    ax_d.legend(
        handles=[
            Patch(facecolor=HCP_COLOR, edgecolor="none", label="HCP 7T (174)"),
            Patch(facecolor=SPACETOP_FILL, edgecolor=SPACETOP_COLOR, linewidth=0.8, label="Spacetop 3T (79)"),
        ],
        loc="lower right", frameon=False, fontsize=6.4,
    )
    fig.text(0.01, 0.188, r"$\bf{d}$  Spatial correlation of cortical maps with ISC", ha="left", va="bottom",
             fontsize=7.8, color=INK)

    for ext in (".pdf", ".png"):
        fig.savefig(out / f"figure4_cortical_maps{ext}", dpi=300)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension", type=Path, default=Path("results/aggregates"))
    ap.add_argument("--figures", type=Path, default=Path("output/figures"))
    args = ap.parse_args()
    adap = args.extension / "adaptation"
    hcp_full = load_maps(adap / "hcp_full_cohort_maps.npz", FULL_HCP_NAMES)
    st_maps = load_maps(adap / "cortical_maps.npz", NAMES)
    hcp_summary = json.loads((adap / "hcp_full_cohort.json").read_text(encoding="utf-8"))["cortical_maps"]
    st_summary = json.loads((adap / "cortical_maps_summary.json").read_text(encoding="utf-8"))["summaries"]["spacetop"]
    sc = matched_scales(hcp_full, st_maps)

    args.figures.mkdir(parents=True, exist_ok=True)
    figure4_side_by_side(hcp_full, st_maps, hcp_summary, st_summary, args.figures, sc)
    figure_four_view(hcp_full, "", args.figures, "supplementary_maps_hcp_full", sc)
    figure_four_view(st_maps, "spacetop", args.figures, "supplementary_maps_spacetop", sc)
    print(f"wrote Figure 4 and two four-view supplementary map figures to {args.figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
