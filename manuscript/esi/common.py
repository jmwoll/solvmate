"""Shared helpers for the ESI scripts (paths, cached CLI runs, LaTeX output).

Every ESI script reads the raw data (BigSolDB 2.2 in the solvmate repository, the external sets in
solvmate/validation/) and writes LaTeX fragments and figures to manuscript/esi/generated/, which
ESI.tex includes. Trained checkpoints and CLI outputs are cached in manuscript/.cache/ (gitignored)
and are recreated automatically when missing; the caches are shared with the analysis notebooks in
manuscript/notebooks/, so both use the same models.

Run all scripts with ``python esi/make_esi.py`` from manuscript/ (or ``make esi``).
"""

from __future__ import annotations

import io
import math
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MANUSCRIPT = Path(__file__).resolve().parent.parent
SM3 = next(
    (p.resolve() for p in (MANUSCRIPT.parent / "sm3", MANUSCRIPT.parent / "solvmate" / "sm3") if p.exists()),
    (MANUSCRIPT.parent / "sm3").resolve(),
)
REPO = SM3.parent
CLI = SM3 / "target" / "release" / "solvmate"
BIGSOLDB = SM3 / "public_domain_data" / "BigSolDBv2.2.csv"
VALID = REPO / "validation"
SPLITS = SM3 / "experiments" / "splits"
CACHE = MANUSCRIPT / ".cache"
TEMP_HEADS = CACHE / "temp_heads"          # shared with temperature_head_external_validation.ipynb
OUT = MANUSCRIPT / "esi" / "generated"
DATA_OUT = MANUSCRIPT / "esi" / "data"
for d in (OUT, DATA_OUT, TEMP_HEADS / "ext"):
    d.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
T0 = 298.15
BIGSOLDB_T_MAX = 425.8                      # highest temperature in BigSolDB 2.2 (K)
LN10_R_KJ = math.log(10) * 8.314462618e-3 * 1000   # kJ/mol per unit B (log10 S per 1000/K)
BLUE, GRAY, GREEN, ORANGE, RED = "#3b75af", "#9a9a9a", "#4a9a5c", "#e1812c", "#c44e52"

sys.path.insert(0, str(SM3 / "experiments"))


# --------------------------------------------------------------------------------------------
# CLI and cached trainings
# --------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def build_cli() -> Path:
    """Builds the solvmate CLI (cargo only rebuilds when the sources changed)."""
    env = {**os.environ, "PATH": str(Path.home() / ".cargo/bin") + ":" + os.environ["PATH"]}
    subprocess.run(["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"], cwd=SM3,
                   check=True, capture_output=True, env=env)
    return CLI


def run_cli(*args) -> str:
    build_cli()
    return subprocess.run([str(CLI), *map(str, args)], check=True, capture_output=True, text=True).stdout


def model(head: str = "vanthoff", seed: int = 42) -> Path:
    """Checkpoint trained with the released protocol (60 epochs, D=96, L=3), cached."""
    out = TEMP_HEADS / f"{head}_seed{seed}.sm3"
    log = TEMP_HEADS / f"{head}_seed{seed}.train.log"
    if not out.exists():
        t0 = time.perf_counter()
        stdout = run_cli("train", "--data", BIGSOLDB, "--out", out, "--epochs", 60, "--hidden", 96,
                         "--layers", 3, "--temp-head", head, "--seed", seed, "--eval-every", 10)
        log.write_text(stdout + f"\nwall_seconds={time.perf_counter() - t0:.1f}\n")
    return out


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def bigsoldb() -> pd.DataFrame:
    """BigSolDB 2.2 with the filter of the Solvmate 3.0 loader (numeric LogS(mol/L), no polymer '-')."""
    raw = pd.read_csv(BIGSOLDB)
    df = raw[pd.to_numeric(raw["LogS(mol/L)"], errors="coerce").notna()
             & (raw["SMILES_Solute"] != "-") & (raw["SMILES_Solvent"] != "-")].copy()
    df["logS"] = df["LogS(mol/L)"].astype(float)
    df["T"] = df["Temperature_K"].astype(float)
    df["source_row"] = df.index
    return df


@lru_cache(maxsize=None)
def split_rows(seed: int) -> pd.Series:
    """Split label (train/valid/test) per BigSolDB source row for one seed."""
    s = pd.read_csv(SPLITS / f"seed{seed}" / "rows.csv")
    return s.set_index("source_row")["split"]


def _novartis_rows():
    db = CACHE / "temp_heads" / "sm1_db" / "data" / "training_data__public_domain.db"
    if not db.exists():
        db.parent.parent.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(["git", "archive", "990a7c5", "data/training_data__public_domain.db"],
                              cwd=REPO, check=True, capture_output=True).stdout
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(db.parent.parent)
    con = sqlite3.connect(db)
    nova = con.execute('SELECT "solute SMILES", "solvent SMILES", conc FROM training_data '
                       'WHERE source="nova" AND dont_use=0').fetchall()
    onsc = {r[0] for r in con.execute('SELECT DISTINCT "solute SMILES" FROM training_data '
                                      'WHERE source="open_notebook" AND dont_use=0')}
    con.close()
    return [(u, v, 298.15, float(c), "", "", "") for u, v, c in nova if u not in onsc]


@lru_cache(maxsize=None)
def external_sets() -> dict[str, list[tuple]]:
    """External sets as rows (solute, solvent spec, T/K, logS, cid, cas, name), before the
    exclusion of BigSolDB solutes (which the CLI performs), exactly as in the notebooks."""
    from run_external_validation import (build_solvent_molar_density_table, extract_mixturesoldb,
                                         extract_onsc, extract_solprop)
    zip_sp = VALID / "SolProp_v1.2_exp.zip"
    solprop_exp = extract_solprop(zip_sp, "SolProp_v1.2/Data/CombiSolu-Exp.csv")
    solprop_hight = extract_solprop(zip_sp, "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
    ms_pure, ms_mix, _ = extract_mixturesoldb(VALID / "MixtureSolDB.csv.zip",
                                              build_solvent_molar_density_table(BIGSOLDB))
    onsc_all, _ = extract_onsc(VALID / "20150430SolubilitiesSum.xlsx")
    onsc_pure = [r for r in onsc_all if ";" not in r[1]]
    sets = {
        "SolProp Exp": solprop_exp,
        "SolProp Exp-HighT": solprop_hight,
        "MixtureSolDB pure": ms_pure,
        "MixtureSolDB binary": ms_mix,
        "ONSC": onsc_pure,
        "Novartis OOD": _novartis_rows(),
        "Pooled pure": solprop_exp + solprop_hight + ms_pure + onsc_pure,
        "Pooled all": solprop_exp + solprop_hight + ms_pure + ms_mix + onsc_all,
    }
    for lo, hi in [(0, 425.8), (425.8, 475), (475, 525), (525, 600)]:
        sets[f"HighT band {lo:.0f}-{hi:.0f} K"] = [r for r in solprop_hight if lo < r[2] <= hi]
    return sets


INDIVIDUAL_SETS = ["SolProp Exp", "SolProp Exp-HighT", "MixtureSolDB pure", "MixtureSolDB binary",
                   "ONSC", "Novartis OOD"]

slug = lambda s: re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

_SUM_RE = [
    re.compile(r"OVERALL \((\d+) unseen, (\d+) ranked, (\d+) cs_25C, (\d+) obs, (\d+) T-curves\):"),
    re.compile(r"All-Cond rho=([-\w.]+) \(median=[-\w.]+, pair=[-\w.]+, abs=[-\w.]+, tau=[-\w.]+\) \| "
               r"Cross-Solvent\(25C\) rho=([-\w.]+)"),
    re.compile(r"Abs MAE=([-\w.]+) RMSE=[-\w.]+ R2=[-\w.]+ \| Within-Solvent dT_MAE=([-\w.]+) \| "
               r"dH_MAE=([-\w.]+) kJ/mol dH_r=([-\w.]+) within_dH_rho=([-\w.]+)"),
]


def validate(head: str, seed: int, ds: str):
    """Runs `solvmate validate-ext` (cached) and returns (summary dict, per-solute frame, bins frame)."""
    base = TEMP_HEADS / "ext" / f"{head}_seed{seed}_{slug(ds)}"
    txt, sol, bins = base.with_suffix(".txt"), base.with_suffix(".solutes.tsv"), base.with_suffix(".bins.csv")
    if not txt.exists():
        from run_external_validation import write_tsv
        ext = base.with_suffix(".input.tsv")
        write_tsv(ext, external_sets()[ds])
        out = run_cli("validate-ext", "--model", model(head, seed), "--train-data", BIGSOLDB,
                      "--ext-data", ext, "--name", slug(ds), "--seed", seed,
                      "--out-solutes", sol, "--out-bins", bins)
        txt.write_text(out)
        ext.unlink()
    out = txt.read_text()
    a, b, c = (r.search(out) for r in _SUM_RE)
    f = lambda x: float(x) if x not in ("nan", "NaN") else np.nan
    n_curves = int(a[5])
    summary = dict(head=head, seed=seed, dataset=ds, n_unseen=int(a[1]), n_ranked=int(a[2]),
                   n_cs=int(a[3]), n_obs=int(a[4]), all_rho=f(b[1]),
                   cs_rho=f(b[2]) if int(a[3]) else np.nan, abs_mae=f(c[1]),
                   dT_mae=f(c[2]) if n_curves else np.nan, dH_mae=f(c[3]) if n_curves else np.nan,
                   within_dH_rho=f(c[5]) if n_curves else np.nan)
    if ds.startswith("Novartis"):      # ordinal classes: no absolute or temperature metrics
        for k in ("abs_mae", "dT_mae", "dH_mae", "within_dH_rho"):
            summary[k] = np.nan
    per = pd.read_csv(sol, sep="\t").assign(head=head, seed=seed, dataset=ds)
    return summary, per, pd.read_csv(bins).assign(head=head, seed=seed, dataset=ds)


_EVAL_RE = re.compile(
    r"TEST \((\d+) solutes, (\d+) obs\): rho=([-\d.]+) \(cs=([-\d.]+), tau=([-\d.]+)\) \| "
    r"MAE=([-\d.]+) R2=([-\d.]+) \| dT_MAE=([-\d.]+) dH_MAE=([-\d.]+) kJ/mol dH_r=([-\d.]+) "
    r"within_dH_rho=([-\d.]+)")


def eval_in_domain(head: str, seed: int) -> dict:
    """`solvmate eval` on the BigSolDB test split of the seed (cached)."""
    cache = TEMP_HEADS / f"{head}_seed{seed}.eval.txt"
    if not cache.exists():
        cache.write_text(run_cli("eval", "--data", BIGSOLDB, "--model", model(head, seed), "--seed", seed))
    m = _EVAL_RE.search(cache.read_text())
    return dict(head=head, seed=seed, dataset="BigSolDB 2.2 test", n_unseen=int(m[1]), n_obs=int(m[2]),
                all_rho=float(m[3]), cs_rho=float(m[4]), abs_mae=float(m[6]), dT_mae=float(m[8]),
                dH_mae=float(m[9]), within_dH_rho=float(m[11]))


# --------------------------------------------------------------------------------------------
# LaTeX output
# --------------------------------------------------------------------------------------------
def tex_escape(s) -> str:
    s = str(s).replace("\\", "\x00")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s.replace("\x00", r"\textbackslash{}")


def smiles_tex(s: str) -> str:
    """SMILES in small monospace that may break after every character (\\smi macro of ESI.tex)."""
    return r"\smi{" + r"\allowbreak{}".join(tex_escape(c) for c in str(s)) + "}"


def fmt(x, digits=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def pm(mean, sd, digits=3) -> str:
    if mean is None or not np.isfinite(mean):
        return "--"
    if sd is None or not np.isfinite(sd):
        return fmt(mean, digits)
    return f"{mean:.{digits}f}$\\pm${sd:.{digits}f}"


def write_tabular(path_name: str, header: list[str], rows: list[list[str]], colspec: str,
                  midrules: tuple[int, ...] = (), size: str = r"\footnotesize") -> None:
    """Writes a booktabs tabular (the table environment and caption live in ESI.tex)."""
    lines = [size, rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / path_name).write_text("\n".join(lines) + "\n")


def write_longtable(path_name: str, header: list[str], rows: list[list[str]], colspec: str,
                    caption: str, label: str) -> None:
    """Writes a longtable (for lists that span pages), including caption and label."""
    head = " & ".join(header) + r" \\"
    lines = [r"\footnotesize", rf"\begin{{longtable}}{{{colspec}}}",
             rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", head, r"\midrule", r"\endfirsthead",
             r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\end{longtable}", r"\normalsize"]
    (OUT / path_name).write_text("\n".join(lines) + "\n")


class Values:
    """Collects numbers quoted in the ESI text as LaTeX macros (\\newcommand)."""

    def __init__(self, prefix: str, script: str):
        assert re.fullmatch(r"[A-Za-z]+", prefix), prefix
        self.prefix, self.script, self.items = prefix, script, {}

    def __setitem__(self, name: str, value) -> None:
        assert re.fullmatch(r"[A-Za-z]+", name), name
        self.items[name] = value

    def write(self) -> None:
        lines = [f"% generated by esi/{self.script} -- do not edit"]
        for k, v in self.items.items():
            lines.append(rf"\newcommand{{\{self.prefix}{k}}}{{{v}}}")
        (OUT / f"{Path(self.script).stem}_values.tex").write_text("\n".join(lines) + "\n")


def savefig(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight")
    print(f"  wrote esi/generated/{name}")


@lru_cache(maxsize=None)
def solvent_names() -> dict[str, str]:
    """Display names of solvents by RDKit canonical SMILES (isomeric and non-isomeric keys): the most
    frequent BigSolDB 2.2 name, else the name of the solvmate solvent catalog (solvent.rs)."""
    from rdkit import Chem
    names = {}

    def add(smi, name):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return
        for iso in (True, False):
            names.setdefault(Chem.MolToSmiles(m, isomericSmiles=iso), name)

    big = bigsoldb()
    for smi, name in big.groupby("SMILES_Solvent").Solvent.agg(lambda s: s.value_counts().index[0]).items():
        add(smi, name)
    src = (SM3 / "crates" / "solvmate-chem" / "src" / "solvent.rs").read_text()
    for name, smi in re.findall(r'SolventInfo \{ name: "([^"]+)", smiles: "([^"]+)"', src):
        add(smi, name)
    return names


def solvent_name(smi: str) -> str:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    names = solvent_names()
    return names.get(Chem.MolToSmiles(m)) or names.get(Chem.MolToSmiles(m, isomericSmiles=False)) or smi
