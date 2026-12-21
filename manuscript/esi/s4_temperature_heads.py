"""ESI Section S4: van 't Hoff and Apelblat heads on external data.

Both heads are trained with the released protocol (60 epochs, D = 96, L = 3) on seeds 42-44 and
evaluated with `solvmate eval` (BigSolDB test split) and `solvmate validate-ext` (external sets,
after the CLI's exclusion of BigSolDB solutes); the high-temperature SolProp set is additionally
evaluated per temperature band. Same computation as
manuscript/notebooks/temperature_head_external_validation.ipynb, Sections 2-4 (shared cache).

Writes s4_heads.tex, s4_paired.tex, s4_bands.tex and the values file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (INDIVIDUAL_SETS, SEEDS, Values, eval_in_domain, fmt, pm, tex_escape, validate,
                    write_tabular)

V = Values("SId", "s4_temperature_heads.py")
HEADS = {"vanthoff": "van~'t~Hoff", "apelblat": "Apelblat"}
SETS = ["BigSolDB 2.2 test"] + INDIVIDUAL_SETS + ["Pooled pure"]
METRICS = ["all_rho", "cs_rho", "abs_mae", "dT_mae", "dH_mae", "within_dH_rho"]
BANDS = ["HighT band 0-426 K", "HighT band 426-475 K", "HighT band 475-525 K", "HighT band 525-600 K"]


def main():
    summ, per = [], []
    for h in HEADS:
        for s in SEEDS:
            summ.append(eval_in_domain(h, s))
            for ds in SETS[1:] + BANDS:
                a, b, _ = validate(h, s, ds)
                summ.append(a)
                per.append(b)
    summ, per = pd.DataFrame(summ), pd.concat(per, ignore_index=True)

    g = summ.groupby(["dataset", "head"])[METRICS]
    m, sd = g.mean(), g.std(ddof=1)
    rows, midrules = [], []
    for ds in SETS:
        midrules.append(len(rows))
        for h, label in HEADS.items():
            rows.append([tex_escape(ds) if h == "vanthoff" else "", label] +
                        [pm(m.loc[(ds, h), k], sd.loc[(ds, h), k], 1 if k == "dH_mae" else 3) for k in METRICS])
    write_tabular("s4_heads.tex", ["dataset", "head", r"$\rho_\mathrm{all}$", r"$\rho_\mathrm{cs}$", "abs MAE",
                                   r"$\Delta T$ MAE", r"$\Delta H_\mathrm{sol}$ MAE", r"$\rho_{\Delta H}$"],
                  rows, "@{}llcccccc@{}", midrules=tuple(midrules[1:]), size=r"\scriptsize")

    # paired per-solute differences (solute values averaged over the seeds)
    prow = []
    for ds in INDIVIDUAL_SETS + ["Pooled pure"]:
        d = per[per.dataset == ds]
        for metric, label, higher_better in [("all_cond_rho", r"$\rho_\mathrm{all}$", True),
                                             ("cs_rho", r"$\rho_\mathrm{cs}$", True),
                                             ("abs_mae", "abs MAE", False)]:
            if ds == "Novartis OOD" and metric != "cs_rho":   # one temperature, ordinal classes
                continue
            w = d.groupby(["canonical_smiles", "head"])[metric].mean().unstack("head").dropna()
            if len(w) < 5:
                continue
            delta = (w["vanthoff"] - w["apelblat"]).to_numpy()
            better = (delta > 1e-9) if higher_better else (delta < -1e-9)
            worse = (delta < -1e-9) if higher_better else (delta > 1e-9)
            prow.append([tex_escape(ds), label, str(len(w)), fmt(w["apelblat"].mean()), fmt(w["vanthoff"].mean()),
                         fmt(delta.mean(), 3, sign=True), f"{better.sum()} / {worse.sum()}"])
    write_tabular("s4_paired.tex", ["dataset", "metric", "solutes", "Apelblat", "van~'t~Hoff",
                                    r"$\Delta$", "vH better / worse"], prow, "@{}llrrrrr@{}")

    # temperature bands of SolProp Exp-HighT
    brow = []
    for ds in BANDS:
        lo, hi = ds.split()[-2].split("-")
        n_obs = int(summ[(summ.dataset == ds)].n_obs.iloc[0])
        n_sol = int(summ[(summ.dataset == ds)].n_unseen.iloc[0])
        brow.append([f"{lo}--{hi}", str(n_sol), str(n_obs)] +
                    [pm(m.loc[(ds, h), "abs_mae"], sd.loc[(ds, h), "abs_mae"], 2) for h in ("apelblat", "vanthoff")])
    write_tabular("s4_bands.tex", ["$T$ band / K", "solutes", "obs.", "Apelblat abs MAE", "van~'t~Hoff abs MAE"],
                  brow, "@{}lrrcc@{}")
    V["HighTVh"] = fmt(m.loc[("SolProp Exp-HighT", "vanthoff"), "abs_mae"], 2)
    V["HighTAp"] = fmt(m.loc[("SolProp Exp-HighT", "apelblat"), "abs_mae"], 2)
    V.write()


if __name__ == "__main__":
    main()
