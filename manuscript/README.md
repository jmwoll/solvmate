# Manuscript & Electronic Supplementary Information (Solvmate 3.0)

Reproducibility scripts, analysis notebooks, and deposited ESI data files accompanying:

> Jan Wollschläger, *Solvmate 3.0 – Physics-informed pairwise graph networks for temperature-dependent solvent recommendation in the browser*, ChemRxiv (2026), <https://doi.org/10.26434/chemrxiv.15014508/v1>.

## Contents

* [`esi/`](esi/) — Section-by-section ESI generation scripts (`s1_datasets.py` to `s8_data_files.py`), shared helpers ([`common.py`](esi/common.py)), and driver ([`make_esi.py`](esi/make_esi.py)).
* [`esi/data/`](esi/data/) — Machine-readable CSV/TSV files deposited with the ESI (Table S19: BigSolDB v2.2 split assignments, per-solute external predictions, tautomer leak audit, temperature-curve fits, and per-solvent error breakdown).
* [`esi/generated/`](esi/generated/) — Pre-generated LaTeX table fragments and vector PDFs included by [`ESI.tex`](ESI.tex).
* [`notebooks/`](notebooks/) — Analysis notebooks, including [`example_cases.ipynb`](notebooks/example_cases.ipynb) (Figure 10 of the main text) and the exploratory notebooks backing ESI Sections S2–S4.
* [`environment.yml`](environment.yml) — Conda/micromamba environment specification (`python=3.12`, `rdkit`, `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`).

## Reproducing the ESI

Create the Python environment and run all ESI sections from `manuscript/`:

```bash
cd manuscript
micromamba create -p ./.conda-env -f environment.yml
./.conda-env/bin/python esi/make_esi.py          # all sections (or e.g. `s1 s5`)
pdflatex ESI.tex && pdflatex ESI.tex
```

The scripts read `BigSolDBv2.2.csv`, the splits, the Chemprop/Solvmate 1.0 comparison results, and `validation/` directly from this repository (`../sm3/` and `../validation/`), build the Rust `solvmate-cli` binary if needed, and cache checkpoints and CLI outputs in `manuscript/.cache/` (gitignored).
