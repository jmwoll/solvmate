"""ESI Section S8: data files deposited with the ESI (manuscript/esi/data/).

Collects the machine-readable results into esi/data/ and writes the file table s8_files.tex.
Run after s1-s7 (it also lists the files those scripts wrote).
"""

from __future__ import annotations

import shutil

import pandas as pd

from common import DATA_OUT, INDIVIDUAL_SETS, SEEDS, SM3, SPLITS, bigsoldb, tex_escape, validate, write_tabular


def main():
    # split assignment per BigSolDB row and per solute, seeds 42-44
    big = bigsoldb()
    rows = pd.DataFrame({"source_row": big.source_row})   # 0-based row index into BigSolDBv2.2.csv
    for s in SEEDS:
        sp = pd.read_csv(SPLITS / f"seed{s}" / "rows.csv").set_index("source_row")["split"]
        rows[f"split_seed{s}"] = rows.source_row.map(sp)
    rows.to_csv(DATA_OUT / "splits_rows.csv", index=False)
    sol = None
    for s in SEEDS:
        d = pd.read_csv(SPLITS / f"seed{s}" / "solutes.csv")
        d = d.rename(columns={"split": f"split_seed{s}", "group_id": f"group_seed{s}"})
        keep = ["canonical_smiles", "parent_key", "pubchem_cid", "n_observations"] if sol is None else []
        d = d[keep + [f"split_seed{s}", f"group_seed{s}"] + (["canonical_smiles"] if sol is not None else [])]
        sol = d if sol is None else sol.merge(d, on="canonical_smiles", how="outer")
    sol.to_csv(DATA_OUT / "splits_solutes.csv", index=False)

    # per-solute results of Solvmate 3.0 on the external sets (released protocol, three seeds)
    per = pd.concat([validate("vanthoff", s, ds)[1] for ds in INDIVIDUAL_SETS for s in SEEDS], ignore_index=True)
    per = per.drop(columns=["head"]).rename(columns={"dataset": "external_set"})
    per.to_csv(DATA_OUT / "external_per_solute_sm3.csv", index=False, float_format="%.4f")
    shutil.copy(SM3 / "experiments" / "chemprop_vs_sm3" / "results" / "chemprop_vs_sm3_public_domain_per_solute.tsv",
                DATA_OUT / "external_per_solute_sm3_vs_chemprop.tsv")

    files = [
        ("splits\\_rows.csv", "split (train/valid/test) of every BigSolDB~2.2 measurement for seeds 42--44, by 0-based row index of \\code{BigSolDBv2.2.csv}"),
        ("splits\\_solutes.csv", "split and group of every BigSolDB~2.2 solute for seeds 42--44"),
        ("external\\_per\\_solute\\_sm3.csv", "per-solute metrics and similarity to the training set of "
                                              "Solvmate~3.0 on every external set, seeds 42--44 (S5)"),
        ("external\\_per\\_solute\\_sm3\\_vs\\_chemprop.tsv", "per-solute metrics of Solvmate~3.0 and "
                                                              "Chemprop~v2, mean over seeds (S5)"),
        ("s1\\_tautomer\\_leaks.csv", "external solutes matched to BigSolDB~2.2 solutes (S1)"),
        ("s2\\_curve\\_fits.csv", "linear, van~'t~Hoff and Apelblat fits of the BigSolDB~2.2 curves (S2)"),
        ("s2\\_apelblat\\_vs\\_vanthoff\\_by\\_form.csv", "curvature test per form-split curve (S2)"),
        ("s6\\_per\\_solvent.csv", "errors by solvent (S6)"),
    ]
    table = []
    for name, desc in files:
        path = DATA_OUT / name.replace("\\_", "_")
        sep = "\t" if path.suffix == ".tsv" else ","
        n = len(pd.read_csv(path, sep=sep, low_memory=False))
        table.append([r"\code{" + name + "}", f"{n:,}", desc])
    write_tabular("s8_files.tex", ["file", "rows", "content"], table, "@{}p{5.6cm}rp{8.4cm}@{}")


if __name__ == "__main__":
    main()
