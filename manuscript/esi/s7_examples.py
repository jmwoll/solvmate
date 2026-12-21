"""ESI Section S7: example rankings for further external solutes.

Selection (deterministic): unseen solutes of SolProp Exp, MixtureSolDB pure and ONSC (seed-42
exclusion) that are drug-sized ( largest fragment 200-600 g/mol, at least one ring, <= 5 H-bond donors,
<= 10 acceptors), are measured near 25 degC (|T - 298.15 K| <= 10 K) in 8-20 solvents, are not
tautomer/protonation leaks (Section S1) and are not among the four main-text examples. The
candidates are ordered by the cross-solvent Spearman rho of the released model, and eight solutes
at evenly spaced positions of this order are shown, so that the selection covers good and poor
rankings alike.

Predictions use the released model (van 't Hoff head, seed 42; identical to
solvmate/docs/solvmate3.sm3). Writes s7_examples.tex (table), s7_examples.pdf and the values file.
"""

from __future__ import annotations

import re
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from common import (CLI, DATA_OUT, GRAY, RED, Values, build_cli, external_sets, fmt, model, savefig,
                    solvent_name, tex_escape, validate, write_tabular)

RDLogger.DisableLog("rdApp.*")
V = Values("SIg", "s7_examples.py")
MAIN_TEXT = {"sulfamethoxypyridazine", "4-methyl-3-nitrobenzoic acid", "haloperidol", "ketoprofen"}
SETS = {"ONSC": "ONSC", "SolProp Exp": "SolProp", "MixtureSolDB pure": "MixtureSolDB"}
N_SHOW = 8
LABEL = {"glycerin": "glycerol", "isopropanol": "2-propanol", "isobutanol": "2-methyl-1-propanol",
         "sec-butanol": "2-butanol", "isopentanol": "3-methyl-1-butanol", "n-methylformamide": "N-methylformamide"}
LABEL.update({f"n-{a}anol": f"1-{a}anol" for a in ["prop", "but", "pent", "hex", "hept", "oct", "dec"]})


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


def drug_like(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    main = rdMolStandardize.LargestFragmentChooser().choose(m)
    mw = Descriptors.MolWt(main)
    return (200 <= mw <= 600 and rdMolDescriptors.CalcNumRings(main) >= 1 and Lipinski.NumHDonors(main) <= 5
            and Lipinski.NumHAcceptors(main) <= 10)


def rank(solute: str, d: pd.DataFrame) -> pd.DataFrame:
    labels = {f"{s} ({t - 273.15:.1f}C)": s for s, t in zip(d.solvent, d["T"])}
    out = subprocess.run([str(CLI), "rank", "--model", str(model("vanthoff", 42)), "--solute", solute,
                          "--solvents", ",".join(labels)], check=True, capture_output=True, text=True).stdout
    pred = {}
    for line in out.splitlines():
        m = re.match(r"^\d+\s+(.+?)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+\S+\s+(-?[\d.]+)\s*$", line.strip())
        if m and m[1] in labels:
            pred[labels[m[1]]] = float(m[3])
    return d.assign(pred=d.solvent.map(pred))


def main():
    build_cli()
    leaks = set(pd.read_csv(DATA_OUT / "s1_tautomer_leaks.csv").smiles)
    rows = []
    for ds in SETS:
        per = validate("vanthoff", 42, ds)[1]
        unseen = {canon(s): (s, n, mt) for s, n, mt in zip(per.canonical_smiles, per.name, per.max_tanimoto)
                  if s not in leaks}
        for u, v, t, y, *_ , name in external_sets()[ds]:
            key = canon(u)
            if key in unseen and abs(t - 298.15) <= 10 and canon(v):   # skips spreadsheet junk like '#N/A'
                rows.append(dict(dataset=ds, key=key, solute=u, name=unseen[key][1], max_tan=unseen[key][2],
                                 solvent=canon(v), T=t, logS=y))
    d = pd.DataFrame(rows)
    d["dT"] = (d["T"] - 298.15).abs()
    d = d.sort_values("dT").groupby(["dataset", "key", "solvent"], as_index=False).first()
    n = d.groupby(["dataset", "key"]).solvent.size()
    cand = n[(n >= 8) & (n <= 20)].reset_index()[["dataset", "key"]]
    cand = cand.merge(d.drop_duplicates(["dataset", "key"])[["dataset", "key", "solute", "name", "max_tan"]])
    cand = cand[~cand.name.str.lower().isin(MAIN_TEXT) & cand.solute.map(drug_like)]
    cand = cand.drop_duplicates("key")
    results = {}
    for r in cand.itertuples():
        t = rank(r.solute, d[(d.dataset == r.dataset) & (d.key == r.key)].copy()).dropna(subset=["pred"])
        if len(t) >= 8 and t.logS.nunique() > 1:
            results[(r.dataset, r.key)] = (r, t, t.logS.corr(t.pred, method="spearman"))
    order = sorted(results, key=lambda k: results[k][2])
    pick = [order[int(round(i))] for i in np.linspace(0, len(order) - 1, N_SHOW)]
    V["NCandidates"] = str(len(order))
    V["MedianRho"] = fmt(np.median([results[k][2] for k in order]), 2)

    table = []
    for k in pick:
        r, t, rho = results[k]
        table.append([tex_escape(r.name), SETS[r.dataset], str(len(t)), fmt(r.max_tan, 2), fmt(rho, 2),
                      fmt((t.pred - t.logS).abs().mean(), 2)])
    write_tabular("s7_examples.tex", ["solute", "set", "solvents", "max.\\ Tanimoto", r"$\rho_\mathrm{cs}$",
                                      "abs MAE"], table, "@{}p{6cm}lrrrr@{}")

    plt.rcParams.update({"font.size": 9})
    n_rows = [max(len(results[pick[i]][1]), len(results[pick[i + 1]][1])) for i in range(0, N_SHOW, 2)]
    fig, axes = plt.subplots(N_SHOW // 2, 2, figsize=(10.5, 0.17 * sum(n_rows) + 3.2),
                             gridspec_kw={"height_ratios": n_rows})
    for j, (ax, k) in enumerate(zip(axes.flat, pick)):
        r, t, rho = results[k]
        t = t.assign(name=t.solvent.map(lambda s: LABEL.get(solvent_name(s), solvent_name(s))))
        t["y_exp"] = t.logS.rank(ascending=False, method="first")
        t["y_pred"] = t.pred.rank(ascending=False, method="first")
        nn = len(t)
        shift = max(3, round(nn / 6))
        for _, s in t.iterrows():
            moved = abs(s.y_exp - s.y_pred) >= shift
            col, lw = (RED, 1.6) if moved else (GRAY, 0.9)
            ax.plot([0, 1], [s.y_exp, s.y_pred], color=col, lw=lw, marker="o", ms=3)
            ax.text(-0.04, s.y_exp, f"{s['name'][:24]}  {s.logS:+.2f}", ha="right", va="center", fontsize=7,
                    color=col if moved else "black")
            ax.text(1.04, s.y_pred, f"{s.pred:+.2f}  {s['name'][:24]}", ha="left", va="center", fontsize=7,
                    color=col if moved else "black")
        ax.set_xlim(-0.9, 1.9)
        ax.set_ylim(n_rows[j // 2] + 0.5, 0.5)
        ax.axis("off")
        tr = ax.get_xaxis_transform()
        ax.text(0, 1.0, "measured", ha="center", va="bottom", fontweight="bold", fontsize=8, transform=tr)
        ax.text(1, 1.0, "predicted", ha="center", va="bottom", fontweight="bold", fontsize=8, transform=tr)
        ax.set_title(rf"{r.name[:40]} ({SETS[r.dataset]}), {nn} solvents, $\rho$ = {rho:.2f}", fontsize=9, pad=14)
        ax.text(-0.02, 1.0, "ABCDEFGH"[j], transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
    plt.tight_layout()
    savefig(fig, "s7_examples.pdf")
    V.write()


if __name__ == "__main__":
    main()
