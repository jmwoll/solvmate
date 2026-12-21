"""ESI Section S6: error analysis by solvent (new ESI experiment).

For each seed (42, 43, 44), the model trained with the released protocol on that seed's split
predicts every measurement of
  (i)  the BigSolDB 2.2 test solutes of that split (in-domain), and
  (ii) the unseen solutes of the pooled pure-solvent external set (SolProp Exp and Exp-HighT,
       MixtureSolDB pure endpoints, ONSC), i.e. the solutes that remain after the CLI's
       exclusion of BigSolDB solutes,
with `solvmate rank` (all conditions of a solute in one call, as in the workbench). Per solvent:
  * MAE and mean signed error (bias) of the absolute head, pooled over the seeds;
  * the effect of the solvent on the cross-solvent ranking: for every solute with measurements
    near 25 degC (|T - 298.15 K| <= 5 K, closest per solvent) in at least four solvents, Spearman's
    rho of the least-squares ranking is computed with and without that solvent;
    Delta rho = rho(without) - rho(with), averaged over solutes and seeds. A positive value means
    that the solvent is ranked worse than the others.
Only the 72 training solvents are tabulated; external measurements in other solvents are counted.

Predictions are cached in manuscript/.cache/esi_per_solvent/. Writes s6_solvents.tex, s6_bias.pdf,
the values file and data/s6_per_solvent.csv.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

from common import (BLUE, CACHE, CLI, DATA_OUT, GRAY, SEEDS, SPLITS, Values, bigsoldb, build_cli,
                    external_sets, fmt, model, savefig, tex_escape, validate, write_longtable)

RDLogger.DisableLog("rdApp.*")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
V = Values("SIf", "s6_per_solvent.py")
PRED = CACHE / "esi_per_solvent"
PRED.mkdir(parents=True, exist_ok=True)
ROW_RE = re.compile(r"^\d+\s+(.+?)\s+(-?[\d.]+)\s+(-?[\d.]+|nan|NaN|inf)\s+(\S+)\s+(-?[\d.]+|nan|NaN)\s*$")


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m is not None else None


def predict_solute(args):
    """All conditions of one solute in one `rank` call; returns rows with predictions."""
    import subprocess
    model_path, solute, conds = args
    labels = {f"{v} ({t - 273.15:.2f}C)": (v, t) for v, t in conds}
    res = subprocess.run([str(CLI), "rank", "--model", str(model_path), "--solute", solute,
                          "--solvents", ",".join(labels)], capture_output=True, text=True)
    if res.returncode != 0:
        return []
    out = []
    for line in res.stdout.splitlines():
        m = ROW_RE.match(line.strip())
        if m and m[1] in labels:
            v, t = labels[m[1]]
            out.append((solute, v, t, float(m[3]), float(m[5])))
    return out


def predictions(seed: int, name: str, rows: pd.DataFrame) -> pd.DataFrame:
    """rows: solute, solvent (SMILES), T, logS -> adds pred_lsq (ranking) and pred_abs (absolute head)."""
    cache = PRED / f"seed{seed}_{name}.csv"
    if not cache.exists():
        build_cli()
        path = model("vanthoff", seed)
        cond = rows[["solute", "solvent", "T"]].drop_duplicates()
        tasks = [(path, u, list(zip(g.solvent, g["T"]))) for u, g in cond.groupby("solute")]
        with ThreadPoolExecutor(8) as ex:
            out = [r for rs in ex.map(predict_solute, tasks) for r in rs]
        pd.DataFrame(out, columns=["solute", "solvent", "T", "pred_lsq", "pred_abs"]).to_csv(cache, index=False)
    pred = pd.read_csv(cache)
    rows = rows.assign(T=rows["T"].round(2))
    pred = pred.assign(T=pred["T"].round(2)).drop_duplicates(["solute", "solvent", "T"])
    return rows.merge(pred, on=["solute", "solvent", "T"], how="inner")


def in_domain_rows(seed: int) -> pd.DataFrame:
    t = pd.read_csv(SPLITS / f"seed{seed}" / "test.csv")
    t = t[pd.to_numeric(t["LogS(mol/L)"], errors="coerce").notna()]
    return pd.DataFrame({"solute": t.SMILES_Solute, "solvent": t.SMILES_Solvent,
                         "T": t.Temperature_K.astype(float), "logS": t["LogS(mol/L)"].astype(float)})


def external_rows(seed: int) -> pd.DataFrame:
    rows = pd.DataFrame(external_sets()["Pooled pure"],
                        columns=["solute", "solvent", "T", "logS", "cid", "cas", "name"])
    unseen = {canon(s) for s in validate("vanthoff", seed, "Pooled pure")[1].canonical_smiles}
    rows["key"] = rows.solute.map(canon)
    rows = rows[rows.solvent.map(canon).notna()]          # skips spreadsheet junk such as '#N/A' solvents
    return rows[rows.key.isin(unseen - {None})][["solute", "solvent", "T", "logS"]]


def loso(d: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-solvent-out change of the cross-solvent Spearman rho near 25 degC."""
    near = d[(d["T"] - 298.15).abs() <= 5].assign(dT=lambda x: (x["T"] - 298.15).abs())
    near = near.sort_values("dT").groupby(["seed", "solute", "solvent_key"], as_index=False).first()
    out = []
    for (seed, solute), g in near.groupby(["seed", "solute"]):
        if len(g) < 4 or g.logS.nunique() < 2:
            continue
        rho_all = spearmanr(g.logS, g.pred_lsq).statistic
        for i in range(len(g)):
            h = g.drop(g.index[i])
            if h.logS.nunique() < 2 or h.pred_lsq.nunique() < 2:
                continue
            out.append(dict(seed=seed, solute=solute, solvent_key=g.solvent_key.iloc[i],
                            d_rho=spearmanr(h.logS, h.pred_lsq).statistic - rho_all))
    return pd.DataFrame(out)


def per_solvent(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(err=d.pred_abs - d.logS)
    s = d.groupby("solvent_key").agg(n=("err", "size"), solutes=("solute", "nunique"),
                                     mae=("err", lambda e: e.abs().mean()), bias=("err", "mean"))
    lo = loso(d)
    s = s.join(lo.groupby("solvent_key").agg(n_rank=("d_rho", "size"), d_rho=("d_rho", "mean")))
    return s


def main():
    big = bigsoldb()
    names = big.groupby("SMILES_Solvent").Solvent.agg(lambda s: s.value_counts().index[0])
    key_of_train = {canon(s): s for s in names.index}
    parts = {}
    for label, getter in [("in-domain", in_domain_rows), ("external", external_rows)]:
        frames, expected = [], 0
        for seed in SEEDS:
            rows = getter(seed)
            expected += len(rows)
            frames.append(predictions(seed, label, rows).assign(seed=seed))
        d = pd.concat(frames, ignore_index=True)
        V[f"NMissing{'In' if label == 'in-domain' else 'Ext'}"] = f"{expected - len(d):,}"
        d["solvent_key"] = d.solvent.map(lambda s: key_of_train.get(canon(s)))
        parts[label] = d
        print(f"  {label}: {len(d):,} predicted measurements")
    ext = parts["external"]
    V["NExtOther"] = f"{int(ext.solvent_key.isna().sum()):,}"
    V["NExt"] = f"{len(ext):,}"
    V["NInDomain"] = f"{len(parts['in-domain']):,}"
    V["MaeInDomain"] = fmt((parts["in-domain"].pred_abs - parts["in-domain"].logS).abs().mean(), 3)

    tab = per_solvent(parts["in-domain"]).add_prefix("in_").join(
        per_solvent(ext.dropna(subset=["solvent_key"])).add_prefix("ext_"), how="outer")
    tab.index = tab.index.map(lambda k: names[k])
    tab = tab.sort_values("in_n", ascending=False)
    tab.to_csv(DATA_OUT / "s6_per_solvent.csv", float_format="%.4f")

    n = lambda v: "--" if not np.isfinite(v) else f"{v:,.0f}"
    rows = [[tex_escape(s), n(r.in_n), fmt(r.in_mae, 2), fmt(r.in_bias, 2, sign=True),
             fmt(r.in_d_rho, 3, sign=True) if r.in_n_rank >= 5 else "--",
             n(r.ext_n), fmt(r.ext_mae, 2), fmt(r.ext_bias, 2, sign=True),
             fmt(r.ext_d_rho, 3, sign=True) if r.ext_n_rank >= 5 else "--"] for s, r in tab.iterrows()]
    write_longtable("s6_solvents.tex",
                    ["solvent", r"$n$", "MAE", "bias", r"$\Delta\rho_\mathrm{cs}$",
                     r"$n$", "MAE", "bias", r"$\Delta\rho_\mathrm{cs}$"], rows,
                    "@{}lrrrrrrrr@{}",
                    caption=r"Errors by solvent for the BigSolDB~2.2 test solutes (in-domain, columns 2--5) "
                            r"and for the unseen solutes of the pooled pure-solvent external set (columns "
                            r"6--9), pooled over the models of seeds 42--44. $n$: measurements; MAE and bias "
                            r"(predicted minus measured) of the absolute head in log units; "
                            r"$\Delta\rho_\mathrm{cs}$: mean change of the cross-solvent Spearman "
                            r"coefficient when the solvent is left out (positive: the solvent is ranked "
                            r"worse than the others; shown for at least five solutes).",
                    label="tab:esi-per-solvent")

    # figure: bias vs. MAE per solvent, in-domain and external
    top = tab.sort_values("in_n", ascending=False).head(30).index     # the 30 most frequent solvents
    fig, ax = plt.subplots(1, 2, figsize=(12, 7.5))
    for a, (pre, title, col) in zip(ax, [("in_", "A  BigSolDB 2.2 test (in-domain)", BLUE),
                                         ("ext_", "B  pooled pure external set (unseen solutes)", GRAY)]):
        t = tab.loc[top][tab.loc[top, f"{pre}n"] >= 30].sort_values(f"{pre}bias")
        a.barh(range(len(t)), t[f"{pre}bias"], xerr=None, color=col)
        a.set_yticks(range(len(t)), t.index, fontsize=9)
        a.axvline(0, color="k", lw=0.8)
        a.set(xlabel="mean signed error of the absolute head / log units")
        a.set_title(title, loc="left", fontweight="bold", fontsize=10)
    plt.tight_layout()
    savefig(fig, "s6_bias.pdf")
    V.write()


if __name__ == "__main__":
    main()
