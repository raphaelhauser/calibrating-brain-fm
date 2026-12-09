"""Supplementary tables of the adaptation manuscript, from participant-free aggregates only.

    python analysis/adaptation_tables.py --extension results/aggregates --tables output/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

M3, M4 = "tfMRI_MOVIE3_7T_PA", "tfMRI_MOVIE4_7T_AP"
BUDGETS = (("f1_16", 91), ("f1_4", 356), ("f1_2", 710), ("f1", 1418))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def num(x: float, places: int = 4, sign: bool = True) -> str:
    text = f"{x:+.{places}f}" if sign else f"{x:.{places}f}"
    return "$" + text.replace("-", "{-}") + "$"


def interval(s: dict, key: str = "ci95_family_bootstrap") -> str:
    lo, hi = s[key]
    return f"{num(lo, sign=False)} to {num(hi, sign=False)}"


def cell(s: dict, key: str = "ci95_family_bootstrap") -> str:
    return f"{num(s['mean'])} ({interval(s, key)})"


def per_run_rows(ext: Path) -> list[tuple[str, dict, dict, dict]]:
    a = ext / "adaptation"
    gain, conf = load(a / "shared_readout_gain.json"), load(a / "personal_correction_confirmation.json")
    spat, joint, up = load(a / "spatial_alignment.json"), load(a / "joint_finetuning.json"), load(a / "upstream_calibration.json")
    return [
        ("Shared readout minus zero-shot", gain["per_run"]["MOVIE3"], gain["per_run"]["MOVIE4"], gain["shared_minus_zero_shot_m34"]),
        ("Ridge correction minus shared readout", conf["per_run"]["MOVIE3"], conf["per_run"]["MOVIE4"], conf["primary_m34"]),
        ("Spatial alignment minus shared readout", spat["gain_over_S"]["map_per_run"][M3],
         spat["gain_over_S"]["map_per_run"][M4], spat["gain_over_S"]["map"]),
        ("Spatial alignment minus ridge correction", spat["primary_per_run"]["MOVIE3"], spat["primary_per_run"]["MOVIE4"],
         spat["primary_map_minus_b2_m34"]),
        ("Joint fine-tuning minus shared readout", joint["improvement_over_S"]["jft_per_run"][M3],
         joint["improvement_over_S"]["jft_per_run"][M4], joint["improvement_over_S"]["jft"]),
        ("Joint fine-tuning minus ridge personalization", joint["accuracy"]["primary_per_run"]["MOVIE3"],
         joint["accuracy"]["primary_per_run"]["MOVIE4"], joint["accuracy"]["primary_jft_minus_b2_m34"]),
        ("Ridge personalization, TRIBE v2 minus input features", up["primary_per_run"]["MOVIE3"],
         up["primary_per_run"]["MOVIE4"], up["primary_final_TRIBE_minus_upstream_m34"]),
    ]


def table_per_run(ext: Path) -> str:
    lines = [r"\begin{tabular}{p{5.2cm}lll}", r"\toprule",
             r"Paired difference & MOVIE3 & MOVIE4 & Both runs \\", r"\midrule"]
    for label, m3, m4, both in per_run_rows(ext):
        lines.append(f"{label} & {cell(m3)} & {cell(m4)} & {cell(both)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


#: The panels of Supplementary Table 2, in print order: a heading, the method arm, its reference arm,
#: where the paired contrast is stored, and which p value is printed. The study's two primary
#: families are Holm-adjusted together; its secondary contrasts are unadjusted.
PER_PARTICIPANT_PANELS = (
    ("Fine-tuning minus frozen comparator (primary, Holm-adjusted)", "ft|{b}", "F*|{b}",
     ("primary", "A|{b}"), "holm_p"),
    ("Shared readout with ridge correction minus shared readout (primary, Holm-adjusted)", "S+R|{b}", "S",
     ("primary", "B|{b}"), "holm_p"),
    ("Frozen comparator minus zero-shot (secondary, unadjusted)", "F*|{b}", "Z0",
     ("secondary", "{b}", "F*_minus_Z0"), "p_two_sided_signflip"),
)
#: The shared readout uses no data from the participant, so its contrast with zero-shot prediction
#: does not depend on the amount; the full amount's bootstrap is printed.
SHARED_REFERENCE = ("Shared readout minus zero-shot (secondary, unadjusted)", "S", "Z0",
                    ("secondary", "f1", "S_minus_Z0"), "p_two_sided_signflip")


def _stat(st: dict, path: tuple, budget: str) -> dict:
    node = st
    for key in path:
        node = node[key.format(b=budget)]
    return node


def per_participant_rows(ext: Path) -> list[tuple[str, list[tuple[str, float, float, dict, float]]]]:
    """Each panel's heading and rows: (labeled rows, method, reference, contrast, printed p)."""
    st = load(ext / "adaptation" / "per_participant_finetuning.json")["stats"]
    panels = []
    for heading, arm, ref, path, p_key in PER_PARTICIPANT_PANELS:
        rows = []
        for key, n_rows in BUDGETS:
            s = _stat(st, path, key)
            rows.append((f"{n_rows:,}", st["arms"][arm.format(b=key)]["own_mean"],
                         st["arms"][ref.format(b=key)]["own_mean"], s, s[p_key]))
        panels.append((heading, rows))
    heading, arm, ref, path, p_key = SHARED_REFERENCE
    s = _stat(st, path, "f1")
    panels.append((heading, [("none", st["arms"][arm]["own_mean"], st["arms"][ref]["own_mean"], s, s[p_key])]))
    return panels


def table_per_participant(ext: Path) -> str:
    lines = [r"\begin{tabular}{rlllll}", r"\toprule",
             r"Labeled rows & Method & Reference & Difference (95\% CI) & $p$ & Above zero \\"]
    for heading, rows in per_participant_rows(ext):
        lines += [r"\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{{heading}}}}} \\\\"]
        for n_rows, arm, ref, s, p in rows:
            lines.append(f"{n_rows} & {num(arm, sign=False)} & {num(ref, sign=False)} & "
                         f"{cell(s, 'ci95_participant_bootstrap')} & {num(p, sign=False)} & "
                         f"${s['n_positive']}$ of ${s['n']}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


#: Labeled calibration seconds of the four nested calibration amounts.
AMOUNTS = (91, 356, 710, 1418)


def contrast_cell(mean: float, ci: list[float], places: int = 4) -> str:
    return f"{num(mean, places)} ({num(ci[0], places, sign=False)} to {num(ci[1], places, sign=False)})"


def resolved(holm: float, ci: list[float]) -> bool:
    """The protocols' claim rule: Holm-adjusted p below 0.05 and an interval excluding zero."""
    return holm < 0.05 and (ci[0] > 0 or ci[1] < 0)


def calibration_primary_rows(ext: Path) -> list[dict]:
    """The five primary slots of the two calibration-amount protocols, with the final Holm values.

    The CPU package's own Holm values held the two fine-tuning slots at p = 1; the fine-tuning
    package recomputed Holm over all five slots with the CPU p-values unchanged, so those are printed.
    """
    a = ext / "adaptation"
    fr, lp = load(a / "calibration_amounts.json"), load(a / "lpft.json")
    final = lp["primary"]
    p1, p2, p4, p5 = fr["primary"]["P1"], fr["primary"]["P2"], final["P4"], final["P5"]
    return [
        {"label": "Ridge correction minus shared readout, area", "stat": p1, "places": 4, "runs": p1["per_run_descriptive"],
         "p": p1["p_signflip"], "holm": final["P1"]["p_holm"], "higher": ("correction higher", "shared readout higher")},
        {"label": "Ridge personalization minus individual FIR model, area", "stat": p2, "places": 4,
         "runs": p2["per_run_descriptive"], "p": p2["p_signflip"], "holm": final["P2"]["p_holm"],
         "higher": ("ridge personalization higher", "FIR model higher")},
        {"label": "Ridge correction on a second encoder, area", "stat": None, "places": 4, "runs": None,
         "p": final["P3"]["p"], "holm": final["P3"]["p_holm"], "higher": None},
        {"label": "Ridge personalization minus LP-FT, area", "stat": p4, "places": 5,
         "runs": p4["per_run_descriptive"], "p": p4["p_signflip"], "holm": p4["p_holm"],
         "higher": ("ridge personalization higher", "LP-FT higher")},
        {"label": "Ridge personalization at 356~s minus LP-FT at 1,418~s", "stat": p5, "places": 4,
         "runs": None, "p": p5["p_signflip"], "holm": p5["p_holm"],
         "higher": ("ridge personalization at 356~s higher", "LP-FT at 1,418~s higher")},
    ]


def table_calibration_primaries(ext: Path) -> str:
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.6cm}lllllll}", r"\toprule",
             r"Primary contrast & Both test runs (95\% CI) & MOVIE3 & MOVIE4 & $p$ & Holm $p$ & Above zero & Reading \\",
             r"\midrule"]
    for row in calibration_primary_rows(ext):
        s, k = row["stat"], row["places"]
        p, holm = num(row["p"], sign=False), num(row["holm"], sign=False)
        if s is None:
            lines.append(f"{row['label']} & not run & -- & -- & $1$ & $1$ & -- & not run \\\\")
            continue
        runs = ([contrast_cell(row["runs"][r]["mean"], row["runs"][r]["ci95"], k) for r in ("MOVIE3", "MOVIE4")]
                if row["runs"] else ["--", "--"])
        if resolved(row["holm"], s["ci95"]):
            reading = row["higher"][0] if s["mean"] > 0 else row["higher"][1]
        else:
            reading = "not resolved"
        lines.append(f"{row['label']} & {contrast_cell(s['mean'], s['ci95'], k)} & {runs[0]} & {runs[1]} & {p} & {holm} & "
                     f"${s['n_positive']}$ of ${s['n']}$ & {reading} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def calibration_amount_rows(ext: Path) -> tuple[list, list, dict]:
    """Levels and pointwise paired differences at each amount, and the simultaneous band of the
    LP-FT difference. The LP-FT rows print five decimals, as the text does."""
    a = ext / "adaptation"
    fr, lp = load(a / "calibration_amounts.json"), load(a / "lpft.json")
    lev, sec = fr["levels"], fr["secondary"]

    def level(arm: str) -> list[float]:
        return [lev[arm][f"a{s}"]["m34"] for s in AMOUNTS]

    def per_amount(key: str) -> list[dict]:
        return [sec[key]["per_amount"][f"a{s}"] for s in AMOUNTS]

    levels = [("Ridge personalization", level("R_T")),
              ("Ridge personalization + LP-FT", [lp["levels"]["LPFT"][str(s)]["m34"] for s in AMOUNTS]),
              ("Spatial personalization", level("M_T")),
              ("Individual FIR model", level("FIR")),
              ("Individual single-delay model", level("LAG5"))]
    contrasts = [("Ridge personalization minus shared readout", per_amount("R_T-S_T"), 4),
                 ("Spatial personalization minus shared readout", per_amount("M_T-S_T"), 4),
                 ("Ridge personalization minus LP-FT",
                  [lp["secondary"]["R_T-LPFT"]["per_amount"][str(s)] for s in AMOUNTS], 5),
                 ("Ridge personalization minus FIR model", per_amount("R_T-FIR"), 4),
                 ("FIR model minus zero-shot", per_amount("FIR-Z0"), 4),
                 ("FIR model minus single-delay model", per_amount("FIR-LAG5"), 4)]
    return levels, contrasts, lp["secondary"]["R_T-LPFT"]["simultaneous_band"]


def table_calibration_amounts(ext: Path) -> str:
    levels, contrasts, band = calibration_amount_rows(ext)
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.8cm}llll}", r"\toprule",
             r"Labeled calibration seconds & 91 & 356 & 710 & 1,418 \\", r"\midrule",
             r"\multicolumn{5}{l}{\textit{Held-out accuracy}} \\"]
    for label, values in levels:
        lines.append(f"{label} & " + " & ".join(num(v, sign=False) for v in values) + r" \\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{\textit{Paired difference, mean (pointwise 95\% CI); participants above zero}} \\"]
    for label, stats, places in contrasts:
        cells = [f"{contrast_cell(s['mean'], s['ci95'], places)}; ${s['n_positive']}$" for s in stats]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if places == 5:
            cells = [f"({num(lo, 5, sign=False)} to {num(hi, 5, sign=False)})" for lo, hi in zip(band["lower"], band["upper"])]
            lines.append(r"\quad simultaneous 95\% band & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _steps_selected(tallies: dict, low: int, high: int) -> int:
    """Participants whose selected number of optimizer steps lies in [low, high], step 0 excluded."""
    total = 0
    for key, count in tallies.items():
        if key == "step 0":
            continue
        step = int(key.split(",")[0].split()[1])
        total += count if low <= step <= high else 0
    return total


def lpft_diagnostic_rows(ext: Path) -> list[tuple[str, list, int]]:
    """What validation selected at each amount, and how far the refits moved."""
    sel = load(ext / "adaptation" / "lpft_selection.json")["per_amount"]
    per = [sel[str(s)] for s in AMOUNTS]
    return [
        ("Validation kept step 0, the frozen solution", [d["selected_step0"] for d in per], 0),
        ("Selected 1, 2 or 4 steps", [_steps_selected(d["selected"], 1, 4) for d in per], 0),
        ("Selected 8 or 16 steps", [_steps_selected(d["selected"], 8, 16) for d in per], 0),
        ("Selected 32 steps, the last checkpoint", [d["at_grid_edge"]["step_32"] for d in per], 0),
        ("Selected the larger encoder learning rate", [d["at_grid_edge"]["eta_1e-5"] for d in per], 0),
        ("Selected the smaller encoder learning rate", [d["at_grid_edge"]["eta_1e-6"] for d in per], 0),
        ("Inner-fold correction penalty at a grid edge, training on MOVIE1",
         [d["inner_penalties_at_grid_edge"]["inner1"] for d in per], 0),
        ("Inner-fold correction penalty at a grid edge, training on MOVIE2",
         [d["inner_penalties_at_grid_edge"]["inner2"] for d in per], 0),
        ("Refits: participants with a refit, three seeds each", [3 * (d["cells"] - d["selected_step0"]) for d in per], 0),
        (r"Median relative change of the encoder weights at the refit (\%)",
         [100 * d["relative_change_median"]["encoder"] for d in per], 3),
        (r"Median relative change of the readout weights at the refit (\%)",
         [100 * d["relative_change_median"]["head"] for d in per], 3),
    ]


def table_lpft_diagnostics(ext: Path) -> str:
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{7.6cm}rrrr}", r"\toprule",
             r"Labeled calibration seconds & 91 & 356 & 710 & 1,418 \\", r"\midrule"]
    for label, values, places in lpft_diagnostic_rows(ext):
        cells = [f"${int(v)}$" if places == 0 else num(v, places, sign=False) for v in values]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


#: The fine-tuning confirmation's 12 development recipes, in print order, with their labels.
FT_RECIPES = tuple(
    (f"{arm}@{rate}", label, rate_label)
    for arm, label in (("full", "Full encoder"), ("lora8", "Adapters, rank 8"), ("lora32", "Adapters, rank 32"))
    for rate, rate_label in ((("1e-06", "1e-6"), ("1e-05", "1e-5"), ("3e-05", "3e-5"), ("1e-04", "1e-4"))
                             if arm == "full" else
                             (("1e-05", "1e-5"), ("1e-04", "1e-4"), ("1e-03", "1e-3"), ("3e-03", "3e-3")))
)


def ft_development_rows(ext: Path) -> tuple[list[tuple[str, dict]], float]:
    """Each recipe's scores on HCP calibration-only validation, and the frozen approach's (step 0)."""
    dev = load(ext / "adaptation" / "ft_confirmation_development.json")
    rows = [(f"{label}, rate {rate_label}", dev["scores"][key]) for key, label, rate_label in FT_RECIPES]
    return rows, dev["mean_curves"][dev["winner"]["id"]]["0"]


def table_ft_development(ext: Path) -> str:
    rows, step0 = ft_development_rows(ext)
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.6cm}rrr}", r"\toprule",
             r"Recipe & Score, steps 1--512 & Score, steps 0--512 & Participants at step 0 \\", r"\midrule"]
    for label, sc in rows:
        lines.append(f"{label} & {num(sc['score'], 5, sign=False)} & {num(sc['score_zero_inclusive'], 5, sign=False)} & "
                     f"${sc['participants_best_at_0_zero_inclusive']}$ \\\\")
    lines.append(f"Ridge personalization (step 0) & {num(step0, 5, sign=False)} & & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


#: The confirmation's contrasts in print order: label, amount, key path in the aggregate.
FT_CONTRASTS = (
    ("Primary policy minus ridge personalization (primary)", "2907", ("primary",)),
    ("Best positive step minus ridge personalization", "2907", ("secondary_descriptive", "forced_minus_frozen_2907")),
    ("Readout alone minus ridge personalization", "2907", ("secondary_descriptive", "head_minus_frozen_2907")),
    ("Primary policy minus readout alone", "2907", ("secondary_descriptive", "primary_minus_head_2907")),
    ("Primary policy minus ridge personalization", "1418", ("secondary_descriptive", "bridge_1418", "primary_minus_frozen")),
    ("Best positive step minus ridge personalization", "1418", ("secondary_descriptive", "bridge_1418", "forced_minus_frozen")),
    ("Readout alone minus ridge personalization", "1418", ("secondary_descriptive", "bridge_1418", "head_minus_frozen")),
)


def ft_confirmation_rows(ext: Path) -> list[tuple[str, dict]]:
    ft = load(ext / "adaptation" / "ft_confirmation.json")
    rows = []
    for label, amount, path in FT_CONTRASTS:
        node = ft
        for key in path:
            node = node[key]
        rows.append((f"{label}, {int(amount):,} s", node))
    return rows


def table_ft_confirmation(ext: Path) -> str:
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{6.4cm}lrr}", r"\toprule",
             r"Contrast & Difference (95\% CI) & $p$ & Above zero \\", r"\midrule"]
    for label, s in ft_confirmation_rows(ext):
        lines.append(f"{label} & {contrast_cell(s['mean'], s['ci95_participant_bootstrap'])} & "
                     f"{num(s['p_two_sided_signflip'], 4, sign=False)} & ${s['n_positive']}$ of ${s['n']}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def spacetop_secondary_rows(ext: Path) -> list[tuple[str, dict]]:
    """Secondary contrasts of the Spacetop replication, all at 1,418 labeled seconds and on the
    confound-regressed targets unless the label says otherwise."""
    rep = load(ext / "adaptation" / "spacetop_replication.json")
    rs = rep["secondary_descriptive"]
    return [("Correction minus shared readout (primary)", rep["primary"]),
            ("Own minus another participant's correction", rs["own_minus_other_correction"]),
            ("Another participant's correction minus shared readout", rs["other_correction_minus_shared"]),
            ("Correction minus shared readout, without confound regression", rs["unregressed_primary"]),
            ("Correction minus shared readout, first test session", rs["primary_ses-03"]),
            ("Correction minus shared readout, second test session", rs["primary_ses-04"]),
            ("Correction minus shared readout, all 2,907 calibration seconds", rs["full_2907_minus_shared"]),
            ("Shared readout minus zero-shot", rs["shared_minus_zero_shot"])]


def table_spacetop_secondary(ext: Path) -> str:
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{6.4cm}lrr}", r"\toprule",
             r"Contrast & Difference (95\% CI) & $p$ & Above zero \\", r"\midrule"]
    for label, s in spacetop_secondary_rows(ext):
        lines.append(f"{label} & {contrast_cell(s['mean'], s['ci95_participant_bootstrap'])} & "
                     f"{num(s['p_two_sided_signflip'], 4, sign=False)} & ${s['n_positive']}$ of ${s['n']}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def specificity_rows(ext: Path) -> list[tuple[str, dict, dict, dict, int, int]]:
    sym = load(ext / "symmetric_centring.json")["comparison"]["corrected"]["specificity"]
    spa = load(ext / "spacetop_gates23_regressed.json")
    s3 = spa["gate3_primary_cyclic"]
    spa_diff = {"mean": s3["mean"], "ci95_family_bootstrap": _ci(s3)}
    return [("HCP, TRIBE v2", sym["tribe"], sym["upstream"], sym["tribe_minus_upstream"],
             sym["tribe_minus_upstream"]["n_positive_families"], sym["tribe_minus_upstream"]["n_families"]),
            ("Spacetop, TRIBE v2", spa["gate2"]["tribe"], spa["gate2"]["upstream"], spa_diff, s3["positive_participants"],
             spa["cohort"])]


def _mean(s: dict) -> float:
    return s.get("family_equal_mean", s.get("mean"))


def _ci(s: dict) -> list[float]:
    for key in ("ci95_family_bootstrap", "ci95_participant_bootstrap", "ci95"):
        if key in s:
            return json.loads(s[key]) if isinstance(s[key], str) else s[key]
    raise KeyError("interval")


#: Labeled calibration seconds of the four nested calibration amounts.
AMOUNTS = (91, 356, 710, 1418)


def table_specificity(ext: Path) -> str:
    lines = [r"\begin{tabular}{llll}", r"\toprule",
             r"Cohort and encoder & Learned representation & Input features & Difference, units above zero \\", r"\midrule"]
    for label, learned, inputs, diff, npos, n in specificity_rows(ext):
        def c(s):
            lo, hi = _ci(s)
            return f"{num(_mean(s), sign=False)} ({num(lo, sign=False)} to {num(hi, sign=False)})"
        lo, hi = _ci(diff)
        lines.append(f"{label} & {c(learned)} & {c(inputs)} & {num(_mean(diff))} ({num(lo, sign=False)} to "
                     f"{num(hi, sign=False)}), ${npos}$ of ${n}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def hcp_full_subset_rows(ext: Path) -> list[tuple[str, dict]]:
    """Cohort accounting subsets of the full-cohort HCP run (Supplementary Table)."""
    subs = load(ext / "adaptation" / "hcp_full_cohort.json")["subsets"]
    return [
        ("Original confirmation representatives", subs["confirmation_30"]),
        ("Reserve representatives", subs["reserve_17"]),
        ("All eligible representatives", subs["eligible_47"]),
        ("All members of eligible families", subs["eligible_units_92"]),
        ("All members of previously examined families", subs["previously_examined_units_82"]),
        ("Full HCP cohort", subs["all_174"]),
    ]


def table_hcp_full_cohort_subsets(ext: Path) -> str:
    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{5.5cm}rll}", r"\toprule",
             r"Evaluation group & Participants / families & Family-equal gain (95\% CI) & Positive (part. / fam.) \\",
             r"\midrule"]
    for label, sub in hcp_full_subset_rows(ext):
        s = sub["contrasts_m34"]["B2_minus_S"]["family_equal"]
        lines.append(
            f"{label} & ${s['n_participants']}$ / ${s['n_families']}$ & "
            f"{contrast_cell(s['mean'], s['ci95_family_bootstrap'], 4)} & "
            f"${s['n_positive_participants']}$ of ${s['n_participants']}$ / "
            f"${s['n_positive_families']}$ of ${s['n_families']}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_hcp_full_cohort_sensitivity(ext: Path) -> str:
    """Full-cohort levels, contrasts, family-equal vs participant-equal sensitivity, and per-run gains."""
    all174 = load(ext / "adaptation" / "hcp_full_cohort.json")["subsets"]["all_174"]
    levels = [
        ("Zero-shot prediction", all174["levels_m34"]["Z0"], 4, False),
        ("Shared readout", all174["levels_m34"]["S"], 4, False),
        ("Ridge personalization", all174["levels_m34"]["S_B2"], 4, False),
        ("Another nonrelative's correction", all174["levels_m34"]["other"], 4, False),
        ("Intersubject correlation reference", all174["levels_m34"]["G"], 4, False),
    ]
    contrasts = [
        ("Ridge personalization minus shared readout", all174["contrasts_m34"]["B2_minus_S"], 5, True),
        ("Shared readout minus zero-shot", all174["contrasts_m34"]["S_minus_Z0"], 4, True),
        ("Own minus another nonrelative's correction", all174["contrasts_m34"]["own_minus_other"], 4, True),
        ("Another nonrelative's correction minus shared readout", all174["contrasts_m34"]["other_minus_S"], 4, True),
        ("Reference minus ridge personalization", all174["contrasts_m34"]["G_minus_S_B2"], 4, True),
    ]
    per_run = [
        ("MOVIE3, ridge correction minus shared readout", all174["per_run"]["MOVIE3"]["B2_minus_S"], 5),
        ("MOVIE4, ridge correction minus shared readout", all174["per_run"]["MOVIE4"]["B2_minus_S"], 5),
    ]

    def val_cell(s: dict, places: int, signed: bool) -> str:
        m = num(s["mean"], places, sign=signed)
        ci = s["ci95_family_bootstrap"]
        return f"{m} ({num(ci[0], places, sign=False)} to {num(ci[1], places, sign=False)})"

    lines = [r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.8cm}lll}", r"\toprule",
             r"Quantity & Family-equal (95\% CI) & Participant-equal (95\% CI) & Positive (part. / fam.) \\",
             r"\midrule",
             r"\multicolumn{4}{l}{\textit{Accuracy levels, held-out runs}} \\"]
    for label, entry, places, signed in levels:
        fe, pe = entry["family_equal"], entry["participant_equal"]
        lines.append(f"{label} & {val_cell(fe, places, signed)} & {val_cell(pe, places, signed)} & -- \\\\")
    lines += [r"\midrule", r"\multicolumn{4}{l}{\textit{Paired contrasts, held-out runs}} \\"]
    for label, entry, places, signed in contrasts:
        fe, pe = entry["family_equal"], entry["participant_equal"]
        lines.append(
            f"{label} & {val_cell(fe, places, signed)} & {val_cell(pe, places, signed)} & "
            f"${fe['n_positive_participants']}$ of ${fe['n_participants']}$ / "
            f"${fe['n_positive_families']}$ of ${fe['n_families']}$ \\\\"
        )
    lines += [r"\midrule", r"\multicolumn{4}{l}{\textit{By test run, ridge correction minus shared readout}} \\"]
    for label, entry, places in per_run:
        fe, pe = entry["family_equal"], entry["participant_equal"]
        lines.append(
            f"{label} & {val_cell(fe, places, True)} & {val_cell(pe, places, True)} & "
            f"${fe['n_positive_participants']}$ of ${fe['n_participants']}$ / "
            f"${fe['n_positive_families']}$ of ${fe['n_families']}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_option_b_learning_curves(ext: Path) -> str:
    """Full-cohort ridge personalization learning curves in HCP (174) and Spacetop (79)."""
    a = ext / "adaptation"
    hcp = load(a / "option_b_hcp.json")
    st = load(a / "option_b_spacetop.json")
    fit = load(a / "option_b_fit.json")

    lines = [
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.1cm}llllr}",
        r"\toprule",
        r"Cohort and budget & Accuracy (95\% CI) & Gain vs.\ shared (95\% CI) & $p$ & Positive & Top penalty \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{HCP 7T, 174 participants across 89 families (family-equal)}} \\",
    ]
    hl = hcp["ridge_learning_curve"]["levels_m34"]
    hg = hcp["ridge_learning_curve"]["gain_over_S_m34"]
    hpen = fit["hcp"]["ridge_penalties"]
    for s in AMOUNTS:
        key = f"a{s}"
        lv = hl[key]["family_equal"]
        gv = hg[key]["family_equal"]
        top_n = int(hpen[key].get("1e+10", 0))
        lines.append(
            f"{s:,}~s & {contrast_cell(lv['mean'], lv['ci95_family_bootstrap'], 4).replace('+', '')} & "
            f"{contrast_cell(gv['mean'], gv['ci95_family_bootstrap'], 4)} & "
            f"{num(gv['p_two_sided_family_signflip'], 4, sign=False)} & "
            f"${gv['n_positive_participants']}$ / ${gv['n_positive_families']}$ fam. & "
            f"${top_n}$ of $174$ \\\\"
        )
    h_area = hcp["ridge_learning_curve"]["log_budget_area_gain_over_S"]["family_equal"]
    lines.append(
        f"Log-budget area (91--1,418~s) & -- & {contrast_cell(h_area['mean'], h_area['ci95_family_bootstrap'], 4)} & "
        f"{num(h_area['p_two_sided_family_signflip'], 4, sign=False)} & "
        f"${h_area['n_positive_participants']}$ / ${h_area['n_positive_families']}$ fam. & -- \\\\"
    )

    lines += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Spacetop 3T, 79 participants (confound-regressed primary targets)}} \\",
    ]
    sl = st["ridge_learning_curve"]["levels_matched"]
    sg = st["ridge_learning_curve"]["gain_over_S_matched"]
    spen = fit["spacetop"]["ridge_penalties"]
    for s in AMOUNTS:
        key = f"a{s}"
        lv = sl[key]
        gv = sg[key]
        top_n = int(spen[key].get("1e+10", 0))
        lines.append(
            f"{s:,}~s & {num(lv['mean'], 4, sign=False)} ({num(lv['ci95_participant_bootstrap'][0], 4, sign=False)} to {num(lv['ci95_participant_bootstrap'][1], 4, sign=False)}) & "
            f"{contrast_cell(gv['mean'], gv['ci95_participant_bootstrap'], 4)} & "
            f"{num(gv['p_two_sided_signflip'], 4, sign=False)} & "
            f"${gv['n_positive']}$ of $79$ & ${top_n}$ of $79$ \\\\"
        )
    s_area = st["ridge_learning_curve"]["log_budget_area_gain_over_S"]
    lines.append(
        f"Log-budget area (91--1,418~s) & -- & {contrast_cell(s_area['mean'], s_area['ci95_participant_bootstrap'], 4)} & "
        f"{num(s_area['p_two_sided_signflip'], 4, sign=False)} & "
        f"${s_area['n_positive']}$ of $79$ & -- \\\\"
    )
    lv29 = st["ridge_learning_curve"]["secondary_2907_level"]
    gv29 = st["ridge_learning_curve"]["secondary_2907_gain_over_S"]
    top_29 = int(spen["a2907"].get("1e+10", 0))
    lines.append(
        f"Secondary 2,907~s & {num(lv29['mean'], 4, sign=False)} ({num(lv29['ci95_participant_bootstrap'][0], 4, sign=False)} to {num(lv29['ci95_participant_bootstrap'][1], 4, sign=False)}) & "
        f"{contrast_cell(gv29['mean'], gv29['ci95_participant_bootstrap'], 4)} & "
        f"{num(gv29['p_two_sided_signflip'], 4, sign=False)} & "
        f"${gv29['n_positive']}$ of $79$ & ${top_29}$ of $79$ \\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_option_b_spatial(ext: Path) -> str:
    """Full-cohort 1,418-s spatial personalization in HCP (174) and Spacetop (79)."""
    a = ext / "adaptation"
    hcp = load(a / "option_b_hcp.json")["spatial_1418"]
    st = load(a / "option_b_spacetop.json")["spatial_1418"]

    def fe_cell(node: dict, signed: bool = True) -> str:
        lo, hi = node["ci95_family_bootstrap"]
        return f"{num(node['mean'], 4, sign=signed)} ({num(lo, 4, sign=False)} to {num(hi, 4, sign=False)})"

    def st_cell(node: dict, signed: bool = True) -> str:
        lo, hi = node["ci95_participant_bootstrap"]
        return f"{num(node['mean'], 4, sign=signed)} ({num(lo, 4, sign=False)} to {num(hi, 4, sign=False)})"

    hc = hcp["contrasts_m34"]
    hl = hcp["levels_m34"]
    sc = st["contrasts"]
    sl = st["levels"]
    lines = [
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.6cm}lll}",
        r"\toprule",
        r"Cohort and quantity (1,418~s) & Primary estimate (95\% CI) & $p$ or sensitivity & Positive \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{HCP 7T, 174 participants across 89 families (family-equal primary; participant-equal right)}} \\",
        f"Spatial personalization level & {fe_cell(hl['spatial_1418']['family_equal'], False)} & {fe_cell(hl['spatial_1418']['participant_equal'], False)} & -- \\\\",
        f"Another nonrelative's spatial map & {fe_cell(hl['other_spatial']['family_equal'], False)} & {fe_cell(hl['other_spatial']['participant_equal'], False)} & -- \\\\",
    ]
    for lbl, k, rnode in (
        ("Spatial minus shared readout", "spatial_minus_S", hc["spatial_minus_S"]),
        ("Spatial minus ridge personalization", "spatial_minus_ridge_1418", hc["spatial_minus_ridge_1418"]),
        ("Own minus another nonrelative's map", "own_minus_other_spatial", hc["own_minus_other_spatial"]),
        ("Another's spatial map minus shared", "other_spatial_minus_S", hc["other_spatial_minus_S"]),
        ("Own minus another's ridge correction", "own_minus_other_ridge_1418", hc["own_minus_other_ridge_1418"]),
    ):
        fe, pe = rnode["family_equal"], rnode["participant_equal"]
        lines.append(
            f"{lbl} & {fe_cell(fe)} & $p = {fe['p_two_sided_family_signflip']:.4f}$, pe {fe_cell(pe)} & "
            f"${fe['n_positive_participants']}$ / ${fe['n_positive_families']}$ fam. \\\\"
        )
    for run_lbl in ("MOVIE3", "MOVIE4"):
        rnode = hcp["per_run"][run_lbl]["spatial_minus_ridge_1418"]
        fe, pe = rnode["family_equal"], rnode["participant_equal"]
        lines.append(
            f"{run_lbl}, spatial minus ridge & {fe_cell(fe)} & $p = {fe['p_two_sided_family_signflip']:.4f}$, pe {fe_cell(pe)} & "
            f"${fe['n_positive_participants']}$ / ${fe['n_positive_families']}$ fam. \\\\"
        )
    hadj = hcp["adjacent_vertex_similarity"]
    lines.append(
        f"Adjacent-vertex similarity (S / Ridge / Spatial) & "
        f"{num(hadj['S_mean_over_folds'], 4, sign=False)} / "
        f"{num(hadj['ridge_1418_family_equal'], 4, sign=False)} / "
        f"{num(hadj['spatial_1418_family_equal'], 4, sign=False)} & -- & -- \\\\"
    )

    lines += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Spacetop 3T, 79 participants (confound-regressed primary targets)}} \\",
        f"Spatial personalization level & {st_cell(sl['spatial_1418'], False)} & $p = {sl['spatial_1418']['p_two_sided_signflip']:.4f}$ & -- \\\\",
        f"Another participant's spatial map & {st_cell(sl['other_spatial'], False)} & $p = {sl['other_spatial']['p_two_sided_signflip']:.4f}$ & -- \\\\",
    ]
    for lbl, key in (
        ("Spatial minus shared readout", "spatial_minus_S"),
        ("Spatial minus ridge personalization", "spatial_minus_ridge_1418"),
        ("Own minus another participant's map", "own_minus_other_spatial"),
        ("Another's spatial map minus shared", "other_spatial_minus_S"),
        ("Own minus another's ridge correction", "own_minus_other_ridge_1418"),
    ):
        node = sc[key]
        lines.append(
            f"{lbl} & {st_cell(node)} & $p = {node['p_two_sided_signflip']:.4f}$ & "
            f"${node['n_positive']}$ of $79$ \\\\"
        )
    sadj = st["adjacent_vertex_similarity"]
    lines.append(
        f"Adjacent-vertex similarity (S / Ridge / Spatial) & "
        f"{num(sadj['S_mean_over_folds'], 4, sign=False)} / "
        f"{num(sadj['ridge_1418_mean'], 4, sign=False)} / "
        f"{num(sadj['spatial_1418_mean'], 4, sign=False)} & -- & -- \\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extension", type=Path, default=Path("results/aggregates"))
    ap.add_argument("--tables", type=Path, default=Path("output/tables"))
    args = ap.parse_args()
    args.tables.mkdir(parents=True, exist_ok=True)
    (args.tables / "adaptation_per_run.tex").write_text(table_per_run(args.extension), encoding="utf-8")
    (args.tables / "per_participant_finetuning.tex").write_text(table_per_participant(args.extension), encoding="utf-8")
    (args.tables / "calibration_primaries.tex").write_text(table_calibration_primaries(args.extension), encoding="utf-8")
    (args.tables / "calibration_amounts.tex").write_text(table_calibration_amounts(args.extension), encoding="utf-8")
    (args.tables / "lpft_diagnostics.tex").write_text(table_lpft_diagnostics(args.extension), encoding="utf-8")
    (args.tables / "ft_development.tex").write_text(table_ft_development(args.extension), encoding="utf-8")
    (args.tables / "ft_confirmation.tex").write_text(table_ft_confirmation(args.extension), encoding="utf-8")
    (args.tables / "specificity_endpoints.tex").write_text(table_specificity(args.extension), encoding="utf-8")
    (args.tables / "spacetop_secondary.tex").write_text(table_spacetop_secondary(args.extension), encoding="utf-8")
    (args.tables / "hcp_full_cohort_subsets.tex").write_text(table_hcp_full_cohort_subsets(args.extension), encoding="utf-8")
    (args.tables / "hcp_full_cohort_sensitivity.tex").write_text(table_hcp_full_cohort_sensitivity(args.extension), encoding="utf-8")
    (args.tables / "option_b_learning_curves.tex").write_text(table_option_b_learning_curves(args.extension), encoding="utf-8")
    (args.tables / "option_b_spatial.tex").write_text(table_option_b_spatial(args.extension), encoding="utf-8")
    print(f"wrote thirteen adaptation tables to {args.tables}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
