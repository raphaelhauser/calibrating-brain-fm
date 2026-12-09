"""Figures of the adaptation manuscript, from participant-free aggregates only.

    python analysis/adaptation_figures.py --extension results/aggregates --figures output/figures

Figure 1: the design and headline full-cohort results, distinguishing the shared-readout increment
from personal calibration. Figure 2: (a) paired personalization contrasts across the 30-person
confirmation, the full HCP cohort (174 participants) and Spacetop (79 participants); (b) encoder
fine-tuning procedures against ridge personalization. Figure 3: full-cohort ridge learning curves
(a, b) and absolute 1,418-s accuracy beside intersubject correlation (c). Figure 5: parcel-residual
participant specificity of TRIBE v2's learned representation against its input features.
Supplementary figures: 30-person HCP multi-method learning curve with individual FIR
(`supplementary_fir`), and LP-FT validation accuracy by optimizer step (`supplementary_lpft_validation`). Colours follow the Okabe-Ito palette.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5,
                            "font.family": "DejaVu Sans",
                            "axes.spines.top": False, "axes.spines.right": False})
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

INK, MUTED, RULE = "#111111", "#555555", "#c8c8c8"
ZERO, SHARED = "#9a9a9a", "#4d4d4d"
RIDGE, MAP, JOINT = "#0072B2", "#009E73", "#D55E00"
LPFT, FIR = "#CC79A7", "#000000"
SPACETOP_CURVE = "#D55E00"
INPUTS = "#9a9a9a"
LORA = "#E69F00"
LEARNED = "#0072B2"
ISC_LIGHT, ISC_EDGE = "#dfe6ed", "#34495e"
#: Labeled calibration seconds of the four nested matched amounts.
AMOUNTS = (91, 356, 710, 1418)
SPACETOP_AMOUNTS = (91, 356, 710, 1418, 2907)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def signed(x: float) -> str:
    """A signed value with a typographic minus sign."""
    return f"{x:+.4f}".replace("-", "\u2212")


def ci(s: dict) -> tuple[float, float]:
    """The 95% interval under whichever key the aggregate uses (family or participant bootstrap)."""
    for key in ("ci95_family_bootstrap", "ci95_participant_bootstrap", "ci95"):
        if key in s:
            value = json.loads(s[key]) if isinstance(s[key], str) else s[key]
            return float(value[0]), float(value[1])
    raise KeyError("no 95% interval in this aggregate")


def mean_of(s: dict) -> float:
    return float(s.get("family_equal_mean", s.get("mean")))


def style(ax) -> None:
    ax.tick_params(axis="both", colors=MUTED, labelcolor=INK)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)


def figure_overview(ext: Path, out: Path) -> None:
    """Figure 1: what is calibrated, with whose recordings, and full-cohort gains over zero-shot."""
    from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

    a = ext / "adaptation"
    joint = load(a / "joint_finetuning.json")["accuracy"]["levels_m34"]
    ob_hcp = load(a / "option_b_hcp.json")["spatial_1418"]["levels_m34"]
    ob_st = load(a / "option_b_spacetop.json")["spatial_1418"]["levels"]

    z0_hcp = ob_hcp["Z0"]["family_equal"]["mean"]
    s_hcp = ob_hcp["S"]["family_equal"]["mean"] - z0_hcp
    r_hcp = ob_hcp["ridge_1418"]["family_equal"]["mean"] - z0_hcp
    m_hcp = ob_hcp["spatial_1418"]["family_equal"]["mean"] - z0_hcp
    g_hcp = ob_hcp["G"]["family_equal"]["mean"] - z0_hcp

    z0_st = ob_st["Z0"]["mean"]
    s_st = ob_st["S"]["mean"] - z0_st
    r_st = ob_st["ridge_1418"]["mean"] - z0_st
    m_st = ob_st["spatial_1418"]["mean"] - z0_st
    g_st = ob_st["G"]["mean"] - z0_st

    jft_30 = joint["jft"] - joint["Z0"]

    fig = plt.figure(figsize=(7.2, 4.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 57.6)
    ax.set_aspect("equal")
    ax.axis("off")
    LIGHT = {SHARED: "#e4e4e4", RIDGE: "#d7e8f4", MAP: "#d5eee4", JOINT: "#f8dccb", ZERO: "#f1f1f1"}
    FROZEN_FC, FROZEN_EC = "#e8ebef", "#8a939d"

    def rbox(x0, y0, w, h, fc, ec, lw=0.9, r=0.7):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))

    def label(x, y, text, size=6.0, color=INK, **kw):
        ax.text(x, y, text, fontsize=size, color=color, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"),
                linespacing=1.1, **kw)

    def arrow(x0, y0, x1, y1, color=MUTED, lw=0.8):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6.5, color=color,
                                     lw=lw, shrinkA=0, shrinkB=0))

    def person(x, y, s=1.0, color=RIDGE):
        ax.add_patch(Circle((x, y + 0.75 * s), 0.48 * s, fc=color, ec="none"))
        ax.add_patch(FancyBboxPatch((x - 0.72 * s, y - 0.75 * s), 1.44 * s, 1.0 * s,
                                    boxstyle=f"round,pad=0,rounding_size={0.45 * s}", fc=color, ec="none"))

    def group(x, y, s=1.0):
        person(x - 1.0 * s, y + 0.15 * s, 0.85 * s, "#b9b9b9")
        person(x + 1.0 * s, y + 0.15 * s, 0.85 * s, "#b9b9b9")
        person(x, y, s, SHARED)

    def lock(x, y, s=1.0):
        ax.add_patch(Arc((x, y + 0.45 * s), 0.9 * s, 1.1 * s, theta1=0, theta2=180, color=FROZEN_EC, lw=0.9))
        ax.add_patch(Rectangle((x - 0.62 * s, y - 0.5 * s), 1.24 * s, 0.95 * s, fc=FROZEN_EC, ec="none"))

    def film(x0, y0, w, h):
        ax.add_patch(Rectangle((x0, y0), w, h, fc="#3b3b3b", ec="none"))
        for k in range(6):
            for yy in (y0 + 0.25, y0 + h - 0.75):
                ax.add_patch(Rectangle((x0 + 0.45 + k * (w - 0.9) / 6, yy), 0.5, 0.5, fc="white", ec="none"))
        ax.add_patch(Rectangle((x0 + 0.5, y0 + 1.15), w - 1.0, h - 2.3, fc="#cfd8e3", ec="none"))

    def encoder(x0, y, frozen=True, w=11.0, h=4.2):
        if frozen:
            rbox(x0, y - h / 2, w, h, FROZEN_FC, FROZEN_EC)
            label(x0 + w / 2 - 1.0, y, "encoder", 5.8, INK)
            lock(x0 + w - 1.7, y + 0.05, 0.82)
        else:
            rbox(x0, y - h / 2, w, h, LIGHT[JOINT], JOINT, lw=1.1)
            group(x0 + 1.9, y - 0.35, 0.48)
            person(x0 + 4.0, y - 0.35, 0.52, RIDGE)
            label(x0 + 7.9, y, "encoder\nupdated", 5.6, INK)

    def part(x0, y, text, color, who=None, w=11.4, h=4.2):
        rbox(x0, y - h / 2, w, h, LIGHT[color], color if color != ZERO else "#b9b9b9", lw=1.0)
        if who == "others":
            group(x0 + 2.3, y - 0.35, 0.52)
            label(x0 + 7.2, y, text, 5.7)
        elif who == "viewer":
            person(x0 + 2.1, y - 0.35, 0.58, RIDGE)
            label(x0 + 7.1, y, text, 5.7)
        elif who == "both":
            group(x0 + 1.9, y - 0.35, 0.48)
            person(x0 + 4.0, y - 0.35, 0.52, RIDGE)
            label(x0 + 7.9, y, text, 5.6)
        else:
            label(x0 + w / 2, y, text, 5.7)

    # a: design
    ax.text(0.8, 56.0, "a", fontsize=9, fontweight="bold", color=INK, va="center")
    label(3.0, 56.0, "Calibrate on two movie runs of one viewer, then predict two runs of new movies", 7.1, ha="left")
    person(3.2, 50.0, 1.15, RIDGE)
    label(6.0, 50.0, "this viewer", 6.3, ha="left")
    group(3.2, 44.8, 1.0)
    label(6.0, 44.8, "other viewers", 6.3, ha="left")
    xs = (18.0, 28.0, 39.5, 49.5)
    for k, x0 in enumerate(xs):
        cal = k < 2
        rbox(x0, 48.4, 9.2, 3.2, "#d7e8f4" if cal else "white", RIDGE if cal else INK, lw=0.9, r=0.4)
        label(x0 + 4.6, 50.0, f"run {k + 1}", 5.9)
        if cal:
            for j in range(3):
                rbox(x0 + 0.4 * (2 - j), 43.1 + 0.45 * (2 - j), 8.4, 2.6, "#ededed", "#b9b9b9", lw=0.6, r=0.3)
            label(x0 + 4.2, 44.4, f"run {k + 1}", 5.5, MUTED)
    label(27.6, 53.3, "calibration, 1,418 s", 6.1)
    label(54.1, 53.3, "test: new movies", 6.1)
    label(54.1, 44.4, "not used for fitting", 5.7, MUTED, style="italic")

    film(64.0, 45.4, 8.0, 6.0)
    label(68.0, 43.8, "movie", 5.7, MUTED)
    arrow(72.6, 48.4, 74.9, 48.4)
    encoder(75.2, 48.4, w=11.0)
    label(80.7, 45.3, "TRIBE v2, pretrained", 5.7, MUTED)
    arrow(86.5, 48.4, 88.7, 48.4)
    rbox(89.0, 46.3, 10.4, 4.2, LIGHT[ZERO], "#b9b9b9")
    label(94.2, 48.4, "average\nviewer", 5.9)
    label(94.2, 45.3, "zero-shot prediction", 5.7, MUTED)

    # b: what each method fits; c: full-cohort gains over zero-shot (stacked to show personal part)
    ax.text(0.8, 40.0, "b", fontsize=9, fontweight="bold", color=INK, va="center")
    label(3.0, 40.0, "What each method fits, and with whose calibration data", 7.0, ha="left")
    ax.text(60.0, 40.0, "c", fontsize=9, fontweight="bold", color=INK, va="center")
    label(62.2, 40.0, "Gain over zero-shot (1,418 s)", 7.0, ha="left")

    # (display name, colour, (hcp_shared, hcp_total), (st_shared, st_total))
    rows = [
        ("zero-shot", ZERO, None, None),
        ("shared readout", SHARED, (s_hcp, s_hcp), (s_st, s_st)),
        ("ridge\npersonalization", RIDGE, (s_hcp, r_hcp), (s_st, r_st)),
        ("spatial\npersonalization", MAP, (s_hcp, m_hcp), (s_st, m_st)),
        ("joint fine-tuning", JOINT, (0.0, jft_30), None),
    ]
    ys = [33.4, 27.0, 20.6, 14.2, 7.8]
    for y in ys[1:]:
        ax.plot([0.8, 99.2], [y + 3.2, y + 3.2], color="#ececec", lw=0.6, zorder=0)
    for y, (name, color, *_) in zip(ys, rows):
        ax.add_patch(Circle((1.8, y), 0.68, fc=color, ec="none"))
        label(3.2, y, name, 6.2, ha="left", fontweight="bold")
    ex, b1, b2 = 16.5, 29.8, 43.2
    for y in ys[:4]:
        encoder(ex, y)
        arrow(ex + 11.3, y, b1 - 0.3, y)
    part(b1, ys[0], "released\nreadout", ZERO)
    label(b2, ys[0], "no calibration", 5.6, MUTED, ha="left", style="italic")
    for y in ys[1:4]:
        part(b1, y, "shared\nreadout", SHARED, "others")
    label(b1 + 12.2, ys[2], "+", 7.5, INK)
    part(b2, ys[2], "ridge\ncorrection", RIDGE, "viewer")
    arrow(b1 + 11.7, ys[3], b2 - 0.3, ys[3])
    part(b2, ys[3], "spatial\nmap", MAP, "viewer")
    encoder(ex, ys[4], frozen=False)
    arrow(ex + 11.3, ys[4], b1 - 0.3, ys[4])
    part(b1, ys[4], "readout\nblocks", JOINT, "both")
    label(b2, ys[4], "1 epoch, all weights\nafter extractors", 5.5, MUTED, ha="left", style="italic")

    # c: bars showing shared baseline + personal calibration increment
    x_zero, per_unit = 62.2, 21.5 / 0.02
    for y, (name, color, hcp, st) in zip(ys, rows):
        if hcp is None:
            label(x_zero, y + 1.5, f"zero-shot: {z0_hcp:.4f} (HCP 174), {z0_st:.4f} (Spacetop 79)",
                  5.3, MUTED, ha="left")
            label(x_zero, y - 0.1, "ISC over zero-shot (off scale):", 5.3, MUTED, ha="left", style="italic")
            label(x_zero, y - 1.6, f"+{g_hcp:.4f} (HCP 174), +{g_st:.4f} (Spacetop 79)",
                  5.3, MUTED, ha="left", style="italic")
            continue
        items = ([(hcp[0], hcp[1], y + 0.8, True), (st[0], st[1], y - 0.8, False)]
                 if st is not None else [(hcp[0], hcp[1], y, True)])
        bar_h = 1.35 if st is not None else 2.2
        for sh_part, tot, yy, is_hcp in items:
            ec = "none" if is_hcp else color
            sh_fc = SHARED if is_hcp else LIGHT[SHARED]
            sh_ec = "none" if is_hcp else SHARED
            pers_fc = color if is_hcp else LIGHT[color]
            pers_val = tot - sh_part
            if sh_part > 0 and color != SHARED:
                # Draw shared base then personal increment distinctly stacked
                ax.add_patch(Rectangle((x_zero, yy - bar_h / 2), sh_part * per_unit, bar_h,
                                       fc=sh_fc, ec=sh_ec, lw=0.55))
                ax.add_patch(Rectangle((x_zero + sh_part * per_unit, yy - bar_h / 2), pers_val * per_unit, bar_h,
                                       fc=pers_fc, ec=ec, lw=0.6))
                ax.plot([x_zero + sh_part * per_unit, x_zero + sh_part * per_unit],
                        [yy - bar_h / 2, yy + bar_h / 2], color="white", lw=0.9)
                txt = f"+{tot:.4f} (+{pers_val:.4f})"
            else:
                ax.add_patch(Rectangle((x_zero, yy - bar_h / 2), tot * per_unit, bar_h,
                                       fc=pers_fc, ec=ec, lw=0.6))
                txt = f"+{tot:.4f}" + (" (n=30)" if color == JOINT else "")
            label(x_zero + tot * per_unit + 0.6, yy, txt, 5.45, ha="left")

    # Legend strip above Panel c
    ax.add_patch(Rectangle((60.8, 37.1), 1.4, 0.95, fc=SHARED, ec="none"))
    label(62.6, 37.58, "HCP 7T (174)", 5.3, MUTED, ha="left")
    ax.add_patch(Rectangle((72.2, 37.1), 1.4, 0.95, fc=LIGHT[SHARED], ec=SHARED, lw=0.6))
    label(74.0, 37.58, "Spacetop (79)", 5.3, MUTED, ha="left")
    ax.add_patch(Rectangle((85.2, 37.1), 0.7, 0.95, fc=SHARED, ec="none"))
    ax.add_patch(Rectangle((85.9, 37.1), 0.7, 0.95, fc=RIDGE, ec="none"))
    label(87.0, 37.58, "shared + personal", 5.2, MUTED, ha="left")

    label(x_zero + 0.2, ys[3] - 2.3, "total gain (+personal); paired CIs in Fig. 2a", 5.3, MUTED, ha="left", style="italic")
    ax.plot([x_zero, x_zero], [4.2, ys[1] + 2.4], color=RULE, lw=0.8)
    ax.plot([x_zero, x_zero + 21.5], [4.2, 4.2], color=RULE, lw=0.8)
    for v, text in ((0.0, "0"), (0.01, "0.01"), (0.02, "0.02")):
        xx = x_zero + v * per_unit
        ax.plot([xx, xx], [4.2, 3.6], color=RULE, lw=0.8)
        label(xx, 2.5, text, 5.6, MUTED)
    label(x_zero + 13.0, 1.0, "gain in held-out accuracy (mean vertex correlation)", 5.5, MUTED)

    # Bottom key
    lock(2.2, 1.6, 0.82)
    label(3.6, 1.6, "frozen weights", 5.5, MUTED, ha="left")
    group(14.8, 1.25, 0.52)
    label(16.5, 1.6, "fitted to other viewers", 5.5, MUTED, ha="left")
    person(33.2, 1.25, 0.56, RIDGE)
    label(34.7, 1.6, "fitted to this viewer", 5.5, MUTED, ha="left")
    for ext_ in (".pdf", ".png"):
        fig.savefig(out / f"figure1_overview{ext_}", dpi=300)
    plt.close(fig)


def figure_adaptation(ext: Path, out: Path) -> None:
    """Figure 2: (a) personalization contrasts in both cohorts; (b) encoder fine-tuning procedures
    against ridge personalization. Bold labels are prespecified primary contrasts."""
    a = ext / "adaptation"
    conf = load(a / "personal_correction_confirmation.json")
    ob_hcp = load(a / "option_b_hcp.json")["spatial_1418"]["contrasts_m34"]
    ob_st = load(a / "option_b_spacetop.json")["spatial_1418"]["contrasts"]
    spat, acc = load(a / "spatial_alignment.json"), load(a / "joint_finetuning.json")["accuracy"]
    rep, lp, ft = load(a / "spacetop_replication.json"), load(a / "lpft.json"), load(a / "ft_confirmation.json")
    fsd = ft["secondary_descriptive"]
    p4 = lp["primary"]["P4"]
    lpft_area = {"mean": -p4["mean"], "ci95": [-p4["ci95"][1], -p4["ci95"][0]]}

    def ob_row(entry: dict, fam: bool = True) -> dict:
        if fam:
            return {
                "mean": entry["mean"],
                "ci95_family_bootstrap": entry["ci95_family_bootstrap"],
                "n_positive": entry["n_positive_participants"],
                "n": entry["n_participants"],
            }
        return entry

    # Omit shared_minus_zero_shot (carried in Fig. 1c)
    personal = [
        ("HCP 7T, 30-participant confirmation (1,418 s)", None, None, False),
        ("ridge personalization \u2212 shared readout", conf["primary_m34"], RIDGE, True),
        ("spatial personalization \u2212 shared readout", spat["gain_over_S"]["map"], MAP, False),
        ("spatial personalization \u2212 ridge personalization", spat["primary_map_minus_b2_m34"], MAP, True),
        ("HCP 7T, full cohort (174 participants, 89 families; 1,418 s)", None, None, False),
        ("ridge personalization \u2212 shared readout", load(a / "hcp_full_cohort.json")["subsets"]["all_174"]["contrasts_m34"]["B2_minus_S"]["family_equal"], RIDGE, False),
        ("spatial personalization \u2212 shared readout", ob_row(ob_hcp["spatial_minus_S"]["family_equal"]), MAP, False),
        ("spatial personalization \u2212 ridge personalization", ob_row(ob_hcp["spatial_minus_ridge_1418"]["family_equal"]), MAP, False),
        ("Spacetop 3T, full cohort (79 participants; 1,418 s)", None, None, False),
        ("ridge personalization \u2212 shared readout", rep["primary"], RIDGE, True),
        ("spatial personalization \u2212 shared readout", ob_st["spatial_minus_S"], MAP, False),
        ("spatial personalization \u2212 ridge personalization", ob_st["spatial_minus_ridge_1418"], MAP, False),
    ]
    # The full-cohort ridge row uses family-equal key names; ob_row maps them to the plotted keys.
    personal[5] = (personal[5][0], ob_row(personal[5][1]), RIDGE, False)

    finetune = [
        ("HCP 7T, 30 participants (1,418 s unless noted)", None, None, False),
        ("joint fine-tuning \u2212 zero-shot (1,418 s)", acc["jft_minus_z0"], JOINT, False),
        ("joint fine-tuning \u2212 ridge personalization (1,418 s)", acc["primary_jft_minus_b2_m34"], JOINT, True),
        ("ridge personalization + LP-FT \u2212 ridge personalization (area, 91 to 1,418 s)", lpft_area, LPFT, True),
        ("Spacetop 3T, 79 participants", None, None, False),
        ("ridge personalization + LoRA (HCP-selected) \u2212 ridge personalization (2,907 s)", ft["primary"], LORA, True),
        ("ridge personalization + LoRA (HCP-selected) \u2212 ridge personalization (1,418 s)", fsd["bridge_1418"]["primary_minus_frozen"], LORA, False),
        ("ridge personalization + LoRA (forced update, \u22651 step) \u2212 ridge personalization (2,907 s)", fsd["forced_minus_frozen_2907"], LORA, False),
        ("readout alone, encoder frozen \u2212 ridge personalization (2,907 s)", fsd["head_minus_frozen_2907"], LORA, False),
    ]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.2, 6.2), gridspec_kw={"height_ratios": [len(personal), len(finetune)]})
    for ax, rows, letter, title in ((ax_a, personal, "a", "Personalization contrasts"),
                                    (ax_b, finetune, "b", "Updating the encoder")):
        ys = list(range(len(rows)))[::-1]
        ax.axvline(0, color=RULE, lw=0.9, zorder=0)
        for y, (lbl, s, color, primary) in zip(ys, rows):
            if s is None:
                continue
            lo, hi = ci(s)
            ax.errorbar([s["mean"]], [y], xerr=[[s["mean"] - lo], [hi - s["mean"]]], fmt="o", ms=3.4,
                        mec="none", elinewidth=1.35, capsize=2.1, capthick=0.95, color=color, zorder=3)
            count = f"  {s['n_positive']}/{s['n']}" if "n_positive" in s else ""
            ax.annotate(f"{signed(s['mean'])}{count}", (0.0112, y), xycoords="data", ha="left", va="center",
                        fontsize=6.2, color=INK)
        for y, (lbl, s, *_) in zip(ys, rows):
            if s is None and y != ys[0]:
                ax.axhline(y + 0.5, color=RULE, lw=0.6, ls=":", zorder=0)
        ax.set_xlim(-0.015, 0.0195)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
        for tick, (lbl, s, color, primary) in zip(ax.get_yticklabels(), rows):
            if s is None:
                tick.set_fontstyle("italic")
                tick.set_color(MUTED)
            elif primary:
                tick.set_fontweight("bold")
        ax.set_xticks([-0.01, 0, 0.01])
        ax.set_xticklabels(["\u22120.01", "0", "0.01"], fontsize=6.4)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{letter}   {title}", loc="left", fontsize=8.0, fontweight="bold", color=INK)
        style(ax)
    ax_b.set_xlabel("paired difference in held-out accuracy\n(mean, 95% CI; participants above zero)", fontsize=7)
    fig.tight_layout(h_pad=1.15)
    for ext_ in (".pdf", ".png"):
        fig.savefig(out / f"figure2_adaptation{ext_}", dpi=300)
    plt.close(fig)


def amount_axis(ax, include_2907: bool = True) -> None:
    """Log-scaled calibration-amount axis with discrete sampled budgets."""
    ax.set_xscale("log")
    if include_2907:
        ax.set_xlim(68, 3850)
        ax.set_xticks(SPACETOP_AMOUNTS)
        ax.set_xticklabels([f"{s:,}" for s in SPACETOP_AMOUNTS], fontsize=6.4)
    else:
        ax.set_xlim(70, 1850)
        ax.set_xticks(AMOUNTS)
        ax.set_xticklabels([f"{s:,}" for s in AMOUNTS], fontsize=6.6)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Personal calibration data (labeled seconds)", fontsize=7)


def figure_calibration_amounts(ext: Path, out: Path) -> None:
    """Figure 3: full-cohort ridge personalization learning curves (a, b) and 1,418-s absolute
    accuracy beside empirical ISC (c). No four-decimal labels: printed values live in tables."""
    a = ext / "adaptation"
    hcp = load(a / "option_b_hcp.json")
    st = load(a / "option_b_spacetop.json")

    hcp_levels = [hcp["ridge_learning_curve"]["levels_m34"][f"a{s}"]["family_equal"]["mean"] for s in AMOUNTS]
    hcp_gains = [hcp["ridge_learning_curve"]["gain_over_S_m34"][f"a{s}"]["family_equal"] for s in AMOUNTS]
    st_levels = [st["ridge_learning_curve"]["levels_matched"][f"a{s}"]["mean"] for s in AMOUNTS]
    st_gains = [st["ridge_learning_curve"]["gain_over_S_matched"][f"a{s}"] for s in AMOUNTS]
    st_lvl_2907 = st["ridge_learning_curve"]["secondary_2907_level"]["mean"]
    st_gain_2907 = st["ridge_learning_curve"]["secondary_2907_gain_over_S"]

    hcp_sp = hcp["spatial_1418"]["levels_m34"]
    st_sp = st["spatial_1418"]["levels"]

    fig = plt.figure(figsize=(7.2, 5.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])

    # Panel a: absolute ridge personalization learning curves + reference lines
    hcp_s = hcp_sp["S"]["family_equal"]["mean"]
    hcp_z0 = hcp_sp["Z0"]["family_equal"]["mean"]
    st_s = st_sp["S"]["mean"]
    st_z0 = st_sp["Z0"]["mean"]

    ax_a.axhline(hcp_s, color=RIDGE, lw=0.85, ls="--", alpha=0.55)
    ax_a.axhline(hcp_z0, color=RIDGE, lw=0.85, ls=":", alpha=0.55)
    ax_a.axhline(st_s, color=SPACETOP_CURVE, lw=0.85, ls="--", alpha=0.55)
    ax_a.axhline(st_z0, color=SPACETOP_CURVE, lw=0.85, ls=":", alpha=0.55)

    ax_a.plot(AMOUNTS, hcp_levels, marker="o", ms=4.3, lw=1.6, color=RIDGE, label="HCP 7T (174, family-equal)")
    ax_a.plot(AMOUNTS, st_levels, marker="s", ms=4.0, lw=1.5, color=SPACETOP_CURVE, label="Spacetop 3T (79)")
    ax_a.plot([1418, 2907], [st_levels[-1], st_lvl_2907], lw=1.1, ls="--", color=SPACETOP_CURVE)
    ax_a.plot([2907], [st_lvl_2907], marker="s", ms=4.2, lw=0, color=SPACETOP_CURVE, mfc="white", mew=1.3)

    ax_a.axvline(2030, color="#dddddd", lw=0.9, ls="--", zorder=0)
    ax_a.text(2907, 0.059, "Spacetop\nonly", ha="center", va="bottom", fontsize=5.6, color=MUTED)
    ax_a.annotate("HCP shared / zero-shot", (74, hcp_s), xytext=(0, 3), textcoords="offset points",
                  fontsize=5.4, color=RIDGE, ha="left", va="bottom")
    ax_a.annotate("Spacetop shared / zero-shot", (74, st_z0), xytext=(0, -3), textcoords="offset points",
                  fontsize=5.4, color=SPACETOP_CURVE, ha="left", va="top")

    ax_a.set_ylim(0.055, 0.125)
    ax_a.set_yticks([0.06, 0.08, 0.10, 0.12])
    ax_a.set_yticklabels(["0.06", "0.08", "0.10", "0.12"])
    ax_a.set_ylabel("held-out accuracy\n(mean vertex correlation)", fontsize=7)
    ax_a.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.8)

    # Panel b: pointwise gain over shared readout
    ax_b.axhline(0, color=RULE, lw=0.9, zorder=0)
    ax_b.axvline(2030, color="#dddddd", lw=0.9, ls="--", zorder=0)

    xs_h = [s * 0.96 for s in AMOUNTS]
    xs_s = [s * 1.04 for s in AMOUNTS]
    h_cis = [ci(g) for g in hcp_gains]
    s_cis = [ci(g) for g in st_gains]
    ax_b.vlines(xs_h, [c[0] for c in h_cis], [c[1] for c in h_cis], color=RIDGE, lw=1.5, zorder=2)
    ax_b.plot(xs_h, [g["mean"] for g in hcp_gains], marker="o", ms=4.3, lw=1.3, color=RIDGE, label="HCP 7T (174)", zorder=3)
    ax_b.vlines(xs_s, [c[0] for c in s_cis], [c[1] for c in s_cis], color=SPACETOP_CURVE, lw=1.5, zorder=2)
    ax_b.plot(xs_s, [g["mean"] for g in st_gains], marker="s", ms=4.0, lw=1.3, color=SPACETOP_CURVE, label="Spacetop 3T (79)", zorder=3)

    s_ci_2907 = ci(st_gain_2907)
    ax_b.plot([xs_s[-1], 2907], [st_gains[-1]["mean"], st_gain_2907["mean"]], lw=1.0, ls="--", color=SPACETOP_CURVE)
    ax_b.vlines([2907], [s_ci_2907[0]], [s_ci_2907[1]], color=SPACETOP_CURVE, lw=1.5, zorder=2)
    ax_b.plot([2907], [st_gain_2907["mean"]], marker="s", ms=4.2, lw=0, color=SPACETOP_CURVE, mfc="white", mew=1.3, zorder=3)
    ax_b.text(2907, -0.0085, "Spacetop\nonly", ha="center", va="bottom", fontsize=5.6, color=MUTED)

    ax_b.set_ylim(-0.0095, 0.014)
    ax_b.set_yticks([-0.005, 0.0, 0.005, 0.01])
    ax_b.set_yticklabels(["\u22120.005", "0", "0.005", "0.01"])
    ax_b.set_ylabel("gain over shared readout\n(mean, pointwise 95% CI)", fontsize=7)
    ax_b.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.8)

    for ax, letter, title in ((ax_a, "a", "Ridge personalization accuracy"),
                              (ax_b, "b", "Gain over shared readout")):
        amount_axis(ax, include_2907=True)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", fontsize=8, color=INK)
        style(ax)

    # Panel c: absolute accuracy at 1,418 s beside ISC reference across both full cohorts
    arms = [
        ("zero-shot", "Z0", ZERO, None),
        ("shared readout", "S", SHARED, None),
        ("ridge\npersonalization", "ridge_1418", RIDGE, None),
        ("spatial\npersonalization", "spatial_1418", MAP, None),
        ("ISC reference\n(other viewers' test runs)", "G", ISC_LIGHT, "//"),
    ]
    bar_w = 0.34
    for idx, (lbl, key, color, hatch) in enumerate(arms):
        x_base = idx + (0.28 if key == "G" else 0.0)
        h_e = hcp_sp[key]["family_equal"]
        s_e = st_sp[key]
        h_lo, h_hi = ci(h_e)
        s_lo, s_hi = ci(s_e)
        kw_edge = {"edgecolor": ISC_EDGE if hatch else INK, "linewidth": 0.7}
        if hatch:
            kw_edge["hatch"] = hatch
        # HCP solid, Spacetop lighter
        b1 = ax_c.bar(x_base - bar_w / 2 - 0.02, h_e["mean"], width=bar_w,
                      color=color if not hatch else ISC_LIGHT,
                      edgecolor=ISC_EDGE if hatch else "none",
                      hatch=hatch, zorder=2)
        ax_c.errorbar([x_base - bar_w / 2 - 0.02], [h_e["mean"]],
                      yerr=[[h_e["mean"] - h_lo], [h_hi - h_e["mean"]]],
                      fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.0, zorder=3)
        st_fc = "#eef3f8" if hatch else {"#9a9a9a": "#dfdfdf", "#4d4d4d": "#dcdcdc", RIDGE: "#d7e8f4", MAP: "#d5eee4"}[color]
        st_ec = ISC_EDGE if hatch else color
        b2 = ax_c.bar(x_base + bar_w / 2 + 0.02, s_e["mean"], width=bar_w,
                      color=st_fc, edgecolor=st_ec, linewidth=0.8,
                      hatch=hatch, zorder=2)
        ax_c.errorbar([x_base + bar_w / 2 + 0.02], [s_e["mean"]],
                      yerr=[[s_e["mean"] - s_lo], [s_hi - s_e["mean"]]],
                      fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.0, zorder=3)

    ax_c.axvline(3.64, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax_c.text(4.32, 0.220, "empirical reference\n(other viewers' test recordings)", fontsize=5.8, color=MUTED,
              ha="center", va="bottom", style="italic")

    xticks = [0, 1, 2, 3, 4.28]
    ax_c.set_xticks(xticks)
    ax_c.set_xticklabels([a_[0] for a_ in arms], fontsize=6.5)
    ax_c.set_xlim(-0.55, 5.05)
    ax_c.set_ylim(0.0, 0.25)
    ax_c.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_c.set_yticklabels(["0", "0.05", "0.10", "0.15", "0.20", "0.25"], fontsize=6.5)
    ax_c.set_ylabel("held-out accuracy\n(mean vertex correlation)", fontsize=7)
    ax_c.set_title(r"$\bf{c}$  Full-cohort accuracy at 1,418 s and empirical ISC reference", loc="left", fontsize=8, color=INK)

    from matplotlib.patches import Patch
    leg_patches = [
        Patch(facecolor=SHARED, edgecolor="none", label="HCP 7T (174, family-equal)"),
        Patch(facecolor="#dcdcdc", edgecolor=SHARED, linewidth=0.8, label="Spacetop 3T (79)"),
    ]
    ax_c.legend(handles=leg_patches, loc="upper left", frameon=False, fontsize=6.2)
    style(ax_c)

    fig.tight_layout(h_pad=1.45, w_pad=1.5)
    for ext_ in (".pdf", ".png"):
        fig.savefig(out / f"figure3_calibration_amounts{ext_}", dpi=300)
    plt.close(fig)


def figure_fir_supplement(ext: Path, out: Path) -> None:
    """Supplementary figure: 30-participant HCP multi-method comparison including individual FIR
    and 30-person spatial personalization / LP-FT curves across 91 to 1,418 s."""
    a = ext / "adaptation"
    fr, lp = load(a / "calibration_amounts.json"), load(a / "lpft.json")
    lev, sec = fr["levels"], fr["secondary"]

    def level(arm: str) -> list[float]:
        return [lev[arm][f"a{s}"]["m34"] for s in AMOUNTS]

    lpft = [lp["levels"]["LPFT"][str(s)]["m34"] for s in AMOUNTS]
    fig = plt.figure(figsize=(7.2, 5.15))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.8])
    ax_a, ax_b, ax_c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])

    def references(ax, inline: bool = True) -> None:
        for name, value, color in (("shared readout", lev["S_T"]["m34"], SHARED), ("zero-shot", lev["Z0"]["m34"], ZERO)):
            ax.axhline(value, color=color, lw=0.9, ls="--", zorder=1, label=None if inline else name)
            if inline:
                ax.annotate(name, (1850, value), xytext=(-2, 3), textcoords="offset points", ha="right",
                            va="bottom", fontsize=6.1, color=color)

    def curves(ax, ms: float, labeled: bool) -> None:
        def lab(name: str):
            return name if labeled else None
        ax.plot(AMOUNTS, level("M_T"), marker="^", ms=ms, lw=1.3, color=MAP, label=lab("spatial personalization"))
        ax.plot(AMOUNTS, level("R_T"), marker="o", ms=ms, lw=1.5, color=RIDGE, label=lab("ridge personalization"))
        ax.plot(AMOUNTS, lpft, marker="s", ms=ms + 1.0, lw=1.0, ls=":", color=LPFT, mfc="none", mew=1.1,
                label=lab("ridge personalization + LP-FT"))

    references(ax_a, inline=False)
    curves(ax_a, 4.0, labeled=False)
    ax_a.plot(AMOUNTS, level("FIR"), marker="D", ms=4.0, lw=1.3, color=FIR, mfc="white", label="individual FIR model")
    ax_a.set_ylim(0.0, 0.125)
    ax_a.set_yticks([0.0, 0.04, 0.08, 0.12])
    ax_a.set_yticklabels(["0", "0.04", "0.08", "0.12"])
    ax_a.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), ncol=1, frameon=False, fontsize=6.0, handlelength=2.2)

    references(ax_b)
    curves(ax_b, 4.5, labeled=True)
    ax_b.set_ylim(0.080, 0.122)
    ax_b.set_yticks([0.08, 0.09, 0.10, 0.11, 0.12])
    ax_b.set_yticklabels(["0.08", "0.09", "0.10", "0.11", "0.12"])
    ax_b.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=5.9, handlelength=2.2)

    for ax in (ax_a, ax_b):
        ax.set_ylabel("held-out accuracy\n(mean vertex correlation)", fontsize=7)

    ax_c.axhline(0, color=RULE, lw=0.9, zorder=0)
    for key, color, marker, shift, name in (("R_T-S_T", RIDGE, "o", 0.97, "ridge personalization \u2212 shared readout"),
                                             ("M_T-S_T", MAP, "^", 1.03, "spatial personalization \u2212 shared readout")):
        rows = [sec[key]["per_amount"][f"a{s}"] for s in AMOUNTS]
        xs = [s * shift for s in AMOUNTS]
        ax_c.vlines(xs, [r["ci95"][0] for r in rows], [r["ci95"][1] for r in rows], color=color, lw=1.6, zorder=2)
        ax_c.plot(xs, [r["mean"] for r in rows], marker=marker, ms=4.5, lw=0.9, color=color, label=name, zorder=3)
    ax_c.set_ylim(-0.026, 0.013)
    ax_c.set_yticks([-0.02, -0.01, 0.0, 0.01])
    ax_c.set_yticklabels(["\u22120.02", "\u22120.01", "0", "0.01"])
    ax_c.set_ylabel("difference in held-out accuracy\n(mean, pointwise 95% CI)", fontsize=7)
    ax_c.legend(loc="lower right", frameon=False, fontsize=6.1)

    for ax, letter, title in zip((ax_a, ax_b, ax_c), "abc",
                                 ("All methods (HCP, n = 30)", "Without the FIR model (HCP, n = 30)",
                                  "Difference from shared readout (HCP, n = 30)")):
        amount_axis(ax, include_2907=False)
        ax.tick_params(axis="y", labelsize=6.6)
        ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", fontsize=8, color=INK)
        style(ax)
    fig.tight_layout(h_pad=1.4, w_pad=1.6)
    for ext_ in (".pdf", ".png"):
        fig.savefig(out / f"supplementary_fir{ext_}", dpi=300)
    plt.close(fig)


def figure_lpft_validation(ext: Path, out: Path) -> None:
    """Supplementary figure: mean validation accuracy of ridge personalization + LP-FT by optimizer step."""
    sel = load(ext / "adaptation" / "lpft_selection.json")["per_amount"]
    steps = (0, 1, 2, 4, 8, 16, 32)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, s in zip(axes, AMOUNTS):
        hist = sel[str(s)]["learning_history_means"]
        ax.axhline(0, color=RULE, lw=0.9, zorder=0)
        for rate, color, style_, name in (("1e-06", "#e3a9cc", "-", "encoder rate $10^{-6}$"),
                                          ("1e-05", LPFT, "-", "encoder rate $10^{-5}$")):
            folds = [hist[f"{fold}|{rate}"]["validation_score_at_steps_0_1_2_4_8_16_32"] for fold in ("inner1", "inner2")]
            mean = [(f1 + f2) / 2 for f1, f2 in zip(*folds)]
            ax.plot(range(len(steps)), [m - mean[0] for m in mean], marker="o", ms=3.2, lw=1.2, ls=style_,
                    color=color, label=name)
        cells = sel[str(s)]
        ax.text(0.03, 0.05, f"step 0 selected: {cells['selected_step0']}/{cells['cells']}", transform=ax.transAxes,
                fontsize=6.0, color=MUTED, ha="left", va="bottom")
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels([str(t) for t in steps], fontsize=6.2)
        ax.set_xlabel("optimizer steps", fontsize=6.8)
        ax.set_title(f"{s:,} s", fontsize=7.2, color=INK)
        style(ax)
    axes[0].set_ylim(-0.0040, 0.0008)
    axes[0].set_yticks([-0.003, -0.002, -0.001, 0.0])
    axes[0].set_yticklabels(["\u22120.003", "\u22120.002", "\u22120.001", "0"], fontsize=6.4)
    axes[0].set_ylabel("validation accuracy\nminus step 0", fontsize=6.8)
    axes[-1].legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), frameon=False, fontsize=5.8, handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    for ext_ in (".pdf", ".png"):
        fig.savefig(out / f"supplementary_lpft_validation{ext_}", dpi=300)
    plt.close(fig)


def figure_representation_specificity(ext: Path, out: Path) -> None:
    """Figure 5: separate parcel-residual participant-specificity endpoint, HCP (174) and Spacetop (79)."""
    sym = load(ext / "symmetric_centring.json")["comparison"]["corrected"]["specificity"]
    spa = load(ext / "spacetop_gates23_regressed.json")
    fig, ax = plt.subplots(figsize=(4.3, 3.15))

    gate2 = spa["gate2"]
    rows = [
        ("HCP 7T\n174 participants, 89 families\n(features clip-centered)", sym["upstream"], sym["tribe"], sym["tribe_minus_upstream"]),
        ("Spacetop 3T\n79 participants\n(15 confounds regressed)", gate2["upstream"], gate2["tribe"], spa["gate3_primary_cyclic"]),
    ]
    for x, (lbl, u, t, diff) in enumerate(rows):
        for dx, s, color in ((-0.14, u, INPUTS), (0.14, t, LEARNED)):
            m = mean_of(s)
            lo, hi = ci(s)
            ax.vlines(x + dx, lo, hi, color=color, lw=2.0, zorder=2)
            ax.scatter([x + dx], [m], s=36, color=color, edgecolor="white", linewidth=1.1, zorder=3)
        dm = mean_of(diff)
        lo, hi = ci(diff)
        top = max(ci(u)[1], ci(t)[1])
        ax.annotate(f"difference: {signed(dm)}\n(95% CI {lo:.4f} to {hi:.4f})", (x, top), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.0, color=INK)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 0.062)
    ax.set_yticks([0.0, 0.02, 0.04, 0.06])
    ax.set_yticklabels(["0", "0.02", "0.04", "0.06"], fontsize=6.5)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=6.4)
    ax.set_ylabel("Individual prediction specificity\n(own \u2212 other model correlation)", fontsize=7.0)
    ax.scatter([], [], s=32, color=INPUTS, label="input features (11,008-d)")
    ax.scatter([], [], s=32, color=LEARNED, label="TRIBE v2 representation (2,048-d)")
    ax.legend(loc="upper right", frameon=False, fontsize=6.3, handletextpad=0.3)
    style(ax)
    fig.tight_layout()
    for ext_ in (".pdf", ".png"):
        fig.savefig(out / f"figure5_representation_specificity{ext_}", dpi=300)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension", type=Path, default=Path("results/aggregates"))
    ap.add_argument("--figures", type=Path, default=Path("output/figures"))
    args = ap.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    figure_overview(args.extension, args.figures)
    figure_adaptation(args.extension, args.figures)
    figure_calibration_amounts(args.extension, args.figures)
    figure_representation_specificity(args.extension, args.figures)
    figure_fir_supplement(args.extension, args.figures)
    figure_lpft_validation(args.extension, args.figures)
    print(f"wrote figures 1, 2, 3, 5 and two supplementary figures to {args.figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
