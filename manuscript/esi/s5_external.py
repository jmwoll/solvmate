"""ESI Section S5: external validation per dataset, and performance per similarity bin.

(1) Solvmate 3.0 vs. Chemprop v2 (and Solvmate 1.0 on Novartis OOD): all metrics per benchmark, mean
    and standard deviation over the three seeds, and the paired per-solute comparison (mean difference
    and number of solutes for which either model is better). Source: the benchmark results written
    by solvmate/sm3/experiments/chemprop_vs_sm3/run_chemprop_vs_sm3.py and sm1_vs_sm3/run_sm1_vs_sm3.py
    (results/summary.json); the zero-shot binary mixtures, which Chemprop cannot represent, come from
    `solvmate validate-ext` with the released protocol.
(2) Solvmate 3.0 on the pooled external set (all sets incl. mixtures, as in the main-text figure),
    binned by three definitions of the similarity to the training solutes (ECFP4 Tanimoto): maximum,
    mean of the five most similar, and mean over all training solutes (`validate-ext --out-bins`).

Writes s5_benchmarks.tex, s5_paired.tex, s5_bins.tex, s5_bins.pdf and the values file.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import (BLUE, GRAY, SEEDS, SM3, Values, fmt, pm, savefig, tex_escape, validate,
                    write_tabular)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
V = Values("SIe", "s5_external.py")
EXP = SM3 / "experiments"
BENCH = [("bigsoldb_test", "BigSolDB 2.2 test"), ("SolProp_CombiSolu-Exp", "SolProp Exp"),
         ("SolProp_CombiSolu-Exp-HighT", "SolProp Exp-HighT"), ("MixtureSolDB_PureEndpoints", "MixtureSolDB pure"),
         ("ONSC_Solid_Ambient_Pure", "ONSC"), ("Pooled_All_External_Pure", "Pooled pure"),
         ("Novartis_OOD", "Novartis OOD")]
METRICS = [("all_cond_rho", r"$\rho_\mathrm{all}$", 3), ("cs_rho", r"$\rho_\mathrm{cs}$", 3),
           ("all_cond_tau", r"$\tau_\mathrm{all}$", 3), ("abs_mae", "abs MAE", 3), ("abs_r2", "abs $R^2$", 3),
           ("temp_delta_mae", r"$\Delta T$ MAE", 3), ("dh_mae_kj", r"$\Delta H_\mathrm{sol}$ MAE", 1),
           ("within_solute_dh_rho", r"$\rho_{\Delta H}$", 3)]
NO_ABS = {"Novartis_OOD"}                          # ordinal classes at one temperature
NO_T = {"Novartis_OOD", "ONSC_Solid_Ambient_Pure"}  # single temperature


def main():
    cp = json.loads((EXP / "chemprop_vs_sm3" / "results" / "summary.json").read_text())
    sm1 = json.loads((EXP / "sm1_vs_sm3" / "results" / "summary.json").read_text())
    rows, midrules = [], []
    for key, label in BENCH:
        b = cp[key] if key == "bigsoldb_test" else cp["external_benchmarks"][key]
        midrules.append(len(rows))
        for model, ms in [("Solvmate 3.0", "sm3_mean_std"), ("Chemprop v2", "chemprop_mean_std")]:
            cells = []
            for k, _, d in METRICS:
                v = b[ms].get(k)
                skip = (key in NO_ABS and k.startswith("abs")) or (key in NO_T and k in
                        ("temp_delta_mae", "dh_mae_kj", "within_solute_dh_rho")) or \
                       (key == "Novartis_OOD" and k == "all_cond_rho") or \
                       (key == "SolProp_CombiSolu-Exp-HighT" and k == "cs_rho")
                cells.append("--" if (v is None or skip) else pm(v["mean"], v["std"], d))
            rows.append([tex_escape(label) if model.startswith("Solv") else "", model] + cells)
        if key == "Novartis_OOD":
            s1 = sm1["tier1a_tier2_novartis"]["models"]["SM1_xTB_ET100"]
            rows.append(["", "Solvmate 1.0", "--", pm(s1["mean_rho"], s1["std_rho_seeds"]),
                         pm(s1["mean_tau"], s1["std_tau_seeds"])] + ["--"] * 5)
    # zero-shot binary mixtures (Solvmate 3.0 only)
    binary = pd.DataFrame([validate("vanthoff", s, "MixtureSolDB binary")[0] for s in SEEDS])
    bm, bs = binary.mean(numeric_only=True), binary.std(ddof=1, numeric_only=True)
    midrules.append(len(rows))
    rows.append(["MixtureSolDB binary", "Solvmate 3.0", pm(bm.all_rho, bs.all_rho),
                 pm(bm.cs_rho, bs.cs_rho), "--", pm(bm.abs_mae, bs.abs_mae), "--", pm(bm.dT_mae, bs.dT_mae),
                 pm(bm.dH_mae, bs.dH_mae, 1), pm(bm.within_dH_rho, bs.within_dH_rho)])
    write_tabular("s5_benchmarks.tex", ["benchmark", "model"] + [m[1] for m in METRICS], rows,
                  "@{}ll" + "c" * len(METRICS) + "@{}", midrules=tuple(midrules[1:]), size=r"\scriptsize")
    V["BinaryCs"] = pm(bm.cs_rho, bs.cs_rho)
    V["NBinaryObs"] = f"{int(binary.n_obs.iloc[0]):,}"

    # paired per-solute comparison
    prow = []
    for key, label in BENCH[1:]:
        for k, name in [("all_rho", r"$\rho_\mathrm{all}$"), ("cs_rho", r"$\rho_\mathrm{cs}$"), ("abs_mae", "abs MAE")]:
            t = cp["external_benchmarks"][key]["paired_tests"].get(k)
            if not t or "sm3_wins" not in t or (key in NO_ABS and k == "abs_mae") or (key == "Novartis_OOD" and k == "all_rho"):
                continue
            # the runner counts SM3 - Chemprop > 0 as "sm3_wins" for every metric; for the MAE,
            # a lower value is better, so the two counts are swapped here
            better, worse = (t["cp_wins"], t["sm3_wins"]) if k == "abs_mae" else (t["sm3_wins"], t["cp_wins"])
            prow.append([tex_escape(label), name, str(t["n_paired"]), fmt(t["mean_chemprop"]), fmt(t["mean_sm3"]),
                         fmt(t["delta_sm3_minus_cp"], 3, sign=True), f"{better} / {worse}"])
    write_tabular("s5_paired.tex", ["benchmark", "metric", "solutes", "Chemprop v2", "Solvmate 3.0",
                                    r"$\Delta$", "SM3 better / worse"], prow, "@{}llrrrrr@{}")

    # similarity bins
    bins = pd.concat([validate("vanthoff", s, "Pooled all")[2] for s in SEEDS], ignore_index=True)
    bins.loc[bins.num_cs == 0, "cs_rho"] = np.nan
    bins.loc[bins.num_ranked == 0, "all_cond_rho"] = np.nan
    bins.loc[bins.num_obs == 0, "abs_mae"] = np.nan
    aggs = [("max", "maximum"), ("top5_mean", "mean of top five"), ("mean", "mean over all")]
    g = bins.groupby(["sim_agg", "low", "high"])
    m, sd = g[["num_solutes", "num_cs", "all_cond_rho", "cs_rho", "abs_mae"]].mean(), \
        g[["all_cond_rho", "cs_rho", "abs_mae"]].std(ddof=1)
    trow, midrules = [], []
    for agg, label in aggs:
        midrules.append(len(trow))
        first = True
        for (lo, hi), r in m.loc[agg].iterrows():
            if r.num_solutes == 0:
                continue
            s = sd.loc[(agg, lo, hi)]
            trow.append([label if first else "", f"{lo:.1f}--{hi:.1f}", f"{r.num_solutes:.0f}", f"{r.num_cs:.0f}",
                         pm(r.all_cond_rho, s.all_cond_rho), pm(r.cs_rho, s.cs_rho) if r.num_cs >= 3 else "--",
                         pm(r.abs_mae, s.abs_mae)])
            first = False
    write_tabular("s5_bins.tex", ["similarity", "bin", "solutes", r"$n_\mathrm{cs}$", r"$\rho_\mathrm{all}$",
                                  r"$\rho_\mathrm{cs}$", "abs MAE"], trow, "@{}llrrccc@{}",
                  midrules=tuple(midrules[1:]))

    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharey="row")
    for j, (agg, label) in enumerate(aggs):
        d = m.loc[agg].reset_index()
        e = sd.loc[agg].reset_index()
        keep = d.num_solutes > 0
        x = ((d.low + d.high) / 2)[keep]
        for i, (k, ylab, col) in enumerate([("cs_rho", "cross-solvent ρ", BLUE), ("abs_mae", "abs MAE / log units", GRAY)]):
            ax = axes[i, j]
            ok = keep & ((d.num_cs >= 3) if k == "cs_rho" else True)
            ax.bar(((d.low + d.high) / 2)[ok], d[k][ok], width=0.085, yerr=e[k][ok], color=col, capsize=2)
            for xx, n in zip(x, d.num_solutes[keep]):
                if i == 1:
                    ax.text(xx, 0.02, f"{n:.0f}", ha="center", va="bottom", fontsize=7, rotation=90, color="white")
            ax.set(xlim=(0, 1), ylabel=ylab if j == 0 else "")
            if i == 0:
                ax.set_title(f"{'ABC'[j]}  {label} Tanimoto similarity", loc="left", fontsize=10, fontweight="bold")
            else:
                ax.set_xlabel("similarity bin")
    plt.tight_layout()
    savefig(fig, "s5_bins.pdf")
    V.write()


if __name__ == "__main__":
    main()
