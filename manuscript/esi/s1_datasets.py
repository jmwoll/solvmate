"""ESI Section S1: dataset statistics.

Writes
  s1_sources.tex        per-source statistics (observations, solutes, solvents, temperatures, MW)
  s1_solvents.tex       the 72 BigSolDB 2.2 solvents with molar solubilities, with split counts
  s1_leaks.tex          external solutes that are tautomers / protonation states / salt forms of
                        BigSolDB 2.2 solutes and escaped the hard exclusion of the CLI
  s1_datasets_values.tex  numbers quoted in the text (incl. the UMAP settings of the dataset figure)
and data/s1_tautomer_leaks.csv.

Leak check (as reported in the main text): an unseen external solute counts as leaked if (i) the
first InChIKey block of its largest fragment, uncharged, or (ii) its RDKit canonical tautomer
(non-isomeric) matches a BigSolDB 2.2 solute, or (iii) its name equals the name of its nearest
training solute. Counts are summed over the individual external sets (seed-42 exclusion).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from common import (DATA_OUT, INDIVIDUAL_SETS, SEEDS, SM3, Values, bigsoldb, external_sets, fmt,
                    smiles_tex, split_rows, tex_escape, validate, write_longtable, write_tabular)

RDLogger.DisableLog("rdApp.*")
V = Values("SIa", "s1_datasets.py")


def canon(smi: str):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


def mol_weight(smi: str):
    m = Chem.MolFromSmiles(smi)
    return Descriptors.MolWt(m) if m is not None else np.nan


# ------------------------------------------------------------------ per-source statistics
def source_table():
    big = bigsoldb()
    frames = {"BigSolDB 2.2": pd.DataFrame({"solute": big.SMILES_Solute, "solvent": big.SMILES_Solvent,
                                            "T": big["T"], "logS": big.logS})}
    for name in INDIVIDUAL_SETS:
        frames[name] = pd.DataFrame(external_sets()[name],
                                    columns=["solute", "solvent", "T", "logS", "cid", "cas", "name"])
    unseen = {name: validate("vanthoff", 42, name)[0]["n_unseen"] for name in INDIVIDUAL_SETS}
    def system(spec: str) -> str:
        """Solvent system irrespective of composition: sorted canonical components."""
        comps = [c.split("=")[0] if re.search(r"=[\d.]+$", c) else c for c in str(spec).split(";")]
        return ".".join(sorted(canon(c) or c for c in comps))

    rows = []
    for name, d in frames.items():
        d = d.assign(solute_c=d.solute.map(lambda s: canon(s) or s), system=d.solvent.map(system))
        sol = d.drop_duplicates("solute_c")
        mw = sol.solute.map(mol_weight)
        pairs = d.groupby(["solute_c", "solvent"])["T"].nunique()
        rows.append([tex_escape(name), f"{len(d):,}", f"{d.solute_c.nunique():,}",
                     "--" if name == "BigSolDB 2.2" else f"{unseen[name]:,}",
                     f"{d.system.nunique():,}", f"{len(pairs):,}", f"{100 * (pairs > 1).mean():.0f}",
                     f"{d['T'].min():.0f}--{d['T'].max():.0f}",
                     f"{mw.median():.0f} ({mw.quantile(.25):.0f}--{mw.quantile(.75):.0f})"])
    write_tabular("s1_sources.tex",
                  ["source", "obs.", "solutes", "unseen", "solvents", "pairs", r"pairs $>$1 $T$ (\%)",
                   r"$T$ / K", "MW median (IQR)"], rows, "@{}lrrrrrrrr@{}", midrules=(1,), size=r"\scriptsize")


# ------------------------------------------------------------------ solvents and splits
def solvent_table():
    big = bigsoldb()
    names = big.groupby("SMILES_Solvent").Solvent.agg(lambda s: s.value_counts().index[0])
    stat = big.groupby("SMILES_Solvent").agg(obs=("logS", "size"), solutes=("SMILES_Solute", "nunique"))
    for seed in SEEDS:
        sp = big.source_row.map(split_rows(seed))
        for part in ("train", "valid", "test"):
            stat[f"{part}{seed}"] = big[sp == part].groupby("SMILES_Solvent").size()
    stat = stat.fillna(0).astype(int).sort_values("obs", ascending=False)
    rows = []
    not_in_train = []
    for smi, r in stat.iterrows():
        missing = [s for s in SEEDS if r[f"train{s}"] == 0]
        if missing:
            not_in_train.append((names[smi], missing))
        mark = r"$^\dagger$" if missing else ""
        rows.append([tex_escape(names[smi]) + mark, smiles_tex(smi), f"{r.obs:,}", f"{r.solutes:,}",
                     *(f"{r[f'{p}42']:,}" for p in ("train", "valid", "test"))])
    write_longtable("s1_solvents.tex",
                    ["solvent", "SMILES", "obs.", "solutes", "train", "valid", "test"], rows,
                    "@{}p{4.2cm}p{5.6cm}rrrrr@{}",
                    caption=r"The 72 solvents of BigSolDB~2.2 with molar solubilities, ordered by the number "
                            r"of observations. The last three columns give the observations per split for "
                            r"seed~42. $^\dagger$Not contained in the training split of at least one seed "
                            r"(see text).",
                    label="tab:esi-solvents")
    V["NSolvents"] = len(stat)
    V["NotInTrain"] = "; ".join(f"{tex_escape(n)} (seed{'s' if len(m) > 1 else ''} "
                                f"{', '.join(map(str, m))})" for n, m in not_in_train)
    V["NNotInTrainRows"] = f"{int(stat[[f'train{s}' for s in SEEDS]].eq(0).any(axis=1).mul(stat.obs).sum()):,}"


# ------------------------------------------------------------------ UMAP settings
def umap_settings():
    src = (SM3 / "experiments" / "analyze_datasets_mw_temp_umap.py").read_text()
    get = lambda pat: re.search(pat, src)[1]
    V["UmapNeighbors"] = get(r"n_neighbors=(\d+)")
    V["UmapMinDist"] = get(r"min_dist=([\d.]+)")
    V["UmapMetric"] = get(r'metric="(\w+)"')
    V["UmapSeed"] = get(r"random_state=(\d+)\)")
    V["FpRadius"] = get(r"radius: int = (\d+)")
    V["FpSize"] = get(r"fp_size: int = (\d+)")


# ------------------------------------------------------------------ tautomer / protonation leaks
def leak_table():
    big = bigsoldb().drop_duplicates("SMILES_Solute")[["SMILES_Solute", "Compound_Name"]]
    lfc, unch = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()

    def keys(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return {}
        m = unch.uncharge(lfc.choose(m))
        k = {"InChIKey": Chem.MolToInchiKey(m).split("-")[0]}
        try:
            k["tautomer"] = "T:" + Chem.MolToSmiles(
                te.Canonicalize(Chem.RemoveHs(Chem.MolFromSmiles(Chem.MolToSmiles(m)))), isomericSmiles=False)
        except Exception:
            pass
        return k

    big_index = {}
    for s, n in big.itertuples(index=False):
        for v in keys(s).values():
            big_index.setdefault(v, (s, n))
    norm = lambda x: re.sub(r"[^a-z0-9]", "", str(x).lower())

    hits, n_unseen, n_cs = [], 0, 0
    for ds in INDIVIDUAL_SETS:
        d = validate("vanthoff", 42, ds)[1].drop_duplicates("canonical_smiles")
        n_unseen += len(d)
        n_cs += int(d.cs_rho.notna().sum())
        for r in d.itertuples():
            k = keys(r.canonical_smiles)
            match = next(((how, big_index[v]) for how, v in k.items() if v in big_index), None)
            if match is None and norm(r.name) and norm(r.name) == norm(r.nearest_train_name):
                match = ("name", (r.nearest_train_smiles, r.nearest_train_name))
            if match:
                hits.append(dict(dataset=ds, name=r.name, smiles=r.canonical_smiles, criterion=match[0],
                                 bigsoldb_name=match[1][1], bigsoldb_smiles=match[1][0],
                                 cross_solvent=bool(pd.notna(r.cs_rho))))
    hits = pd.DataFrame(hits)
    hits.to_csv(DATA_OUT / "s1_tautomer_leaks.csv", index=False)
    unnamed = lambda h: pd.isna(h.name) or str(h.name) in ("", h.smiles) or Chem.MolFromSmiles(str(h.name)) is not None
    rows = [["(no name)" if unnamed(h) else tex_escape(h.name), tex_escape(h.dataset), smiles_tex(h.smiles), tex_escape(h.bigsoldb_name),
             h.criterion, "yes" if h.cross_solvent else ""] for h in hits.itertuples()]
    write_longtable("s1_leaks.tex", ["external solute", "set", "external SMILES", "BigSolDB 2.2 solute",
                                     "match", r"$\rho_\mathrm{cs}$"], rows,
                    "@{}>{\\raggedright\\arraybackslash}p{3.1cm}>{\\raggedright\\arraybackslash}p{2.0cm}>{\\raggedright\\arraybackslash}p{4.9cm}>{\\raggedright\\arraybackslash}p{3.1cm}lc@{}",
                    caption=r"External solutes that are tautomers, protonation states or salt forms of a "
                            r"BigSolDB~2.2 solute and therefore escaped the exclusion by canonical SMILES, "
                            r"parent connectivity, PubChem CID and CAS number (seed~42). Match: first "
                            r"InChIKey block of the uncharged largest fragment (InChIKey), RDKit canonical "
                            r"tautomer (tautomer) or identical name of the nearest training solute (name). "
                            r"$\rho_\mathrm{cs}$: the solute enters the cross-solvent metric.",
                    label="tab:esi-leaks")
    V["NUnseen"] = f"{n_unseen:,}"
    V["NCs"] = f"{n_cs:,}"
    V["NLeak"] = f"{len(hits):,}"
    V["NLeakCs"] = f"{int(hits.cross_solvent.sum()):,}"
    V["PctLeak"] = fmt(100 * len(hits) / n_unseen, 1)
    V["PctLeakCs"] = fmt(100 * hits.cross_solvent.sum() / n_cs, 1)
    print(f"  leaks: {len(hits)} of {n_unseen} unseen, {hits.cross_solvent.sum()} of {n_cs} in cs metric")


if __name__ == "__main__":
    source_table()
    solvent_table()
    umap_settings()
    leak_table()
    V.write()
