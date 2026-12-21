"""ESI Section S3: hyperparameter selection on the validation sets.

Same protocol as manuscript/notebooks/hyperparameter_sensitivity.ipynb: one hyperparameter at a
time is varied around the released configuration (van 't Hoff head), each setting trained on seeds
42, 43 and 44; only validation metrics are read. The value with the lowest mean validation MAE is
kept; the selection by the average rank over (rho_all, rho_cs, MAE) and by each Spearman coefficient
alone is shown for comparison. Trainings are cached in manuscript/.cache/hparam/ (shared with the
notebook).

Writes s3_results.tex, s3_selection.tex, s3_epochs.tex, s3_hyperparameters.pdf and the values file.
"""

from __future__ import annotations

import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import BIGSOLDB, CACHE, SEEDS, Values, pm, run_cli, savefig, write_tabular

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
V = Values("SIc", "s3_hyperparameters.py")
HPARAM = CACHE / "hparam"
HPARAM.mkdir(parents=True, exist_ok=True)

BASE = dict(abs_weight=0.4, lr=2e-3, hidden=96, layers=3, epochs=60, batch_solutes=32)
GRID = {"abs_weight": [0.0, 0.1, 0.2, 0.4, 0.7, 1.0, 2.0], "lr": [1e-3, 2e-3, 4e-3],
        "hidden": [64, 96, 128], "layers": [2, 3, 4], "epochs": [40, 60, 80], "batch_solutes": [16, 32, 64]}
FLAG = dict(abs_weight="--abs-weight", lr="--lr", hidden="--hidden", layers="--layers", epochs="--epochs",
            batch_solutes="--batch-solutes")
LABEL = dict(abs_weight=r"$w_\mathrm{abs}$", lr="learning rate", hidden="$D$", layers="$L$", epochs="epochs",
             batch_solutes="solutes per batch")
VAL_RE = re.compile(r"epoch\s+(\d+)/\d+.*\| val all_rho=([-\d.]+) cross_solv_rho=([-\d.]+) abs_MAE=([-\d.]+)")


def run(name, cfg, seed):
    log = HPARAM / f"{re.sub(r'[^A-Za-z0-9.=]+', '_', name)}_seed{seed}.log"
    if not log.exists():
        args = ["train", "--data", BIGSOLDB, "--out", HPARAM / "tmp.sm3", "--temp-head", "vanthoff",
                "--eval-every", "10", "--pair-weight", "1.0", "--seed", str(seed)]
        for k, v in cfg.items():
            args += [FLAG[k], f"{v:g}"]
        t0 = time.perf_counter()
        out = run_cli(*args)
        log.write_text(out + f"\nwall_seconds={time.perf_counter() - t0:.1f}\n")
    return log.read_text()


def value_label(k, v):
    return f"{v:.0e}".replace("e-0", r"\times10^{-") + "}" if k == "lr" else f"{v:g}"


def main():
    configs = [("released", BASE)] + [(f"{k}={v:g}", {**BASE, k: v}) for k, vals in GRID.items()
                                      for v in vals if v != BASE[k]]
    rows, curves = [], []
    for name, cfg in configs:
        for s in SEEDS:
            evals = [(int(m[1]), float(m[2]), float(m[3]), float(m[4]), "*best*" in line)
                     for line in run(name, cfg, s).splitlines() if (m := VAL_RE.search(line))]
            for ep, a, c, mae, _ in evals:
                curves.append(dict(setting=name, seed=s, epoch=ep, all_rho=a, cs_rho=c, mae=mae))
            ep, a, c, mae, _ = [e for e in evals if e[4]][-1]   # the checkpoint that training keeps
            rows.append(dict(setting=name, seed=s, epoch=ep, all_rho=a, cs_rho=c,
                             mae=np.nan if cfg["abs_weight"] == 0 else mae))
    res, curves = pd.DataFrame(rows), pd.DataFrame(curves)
    g = res.groupby("setting", sort=False)
    m, sd = g.mean(numeric_only=True), g.std(ddof=1, numeric_only=True)

    # ------------------------------------------------------------ results per setting
    table, midrules, i = [], [], 0
    for k, vals in GRID.items():
        midrules.append(i)
        for v in vals:
            name = "released" if v == BASE[k] else f"{k}={v:g}"
            val = f"${value_label(k, v)}$" if k == "lr" else value_label(k, v)
            mark = r"\rlap{$^\ast$}" if v == BASE[k] else ""
            table.append([LABEL[k] if v == vals[0] else "", val + mark, pm(m.all_rho[name], sd.all_rho[name]),
                          pm(m.cs_rho[name], sd.cs_rho[name]), pm(m.mae[name], sd.mae[name]),
                          f"{m.epoch[name]:.0f}"])
            i += 1
    write_tabular("s3_results.tex", ["hyperparameter", "value", r"$\rho_\mathrm{all}$", r"$\rho_\mathrm{cs}$",
                                     "MAE", "best epoch"], table, "@{}llcccr@{}", midrules=tuple(midrules[1:]))

    # ------------------------------------------------------------ selection by criterion
    sel, agree = [], {}
    for k, vals in GRID.items():
        names = {("released" if v == BASE[k] else f"{k}={v:g}"): v for v in vals
                 if not (k == "abs_weight" and v == 0)}
        mm = m.loc[list(names)]
        avg_rank = (mm.all_rho.rank(ascending=False) + mm.cs_rho.rank(ascending=False) + mm.mae.rank()) / 3
        picks = [names[mm.mae.idxmin()], names[avg_rank.idxmin()], names[mm.all_rho.idxmax()],
                 names[mm.cs_rho.idxmax()]]
        fmt_v = lambda v: f"${value_label(k, v)}$" if k == "lr" else value_label(k, v)
        sel.append([LABEL[k], fmt_v(BASE[k])] + [fmt_v(p) for p in picks])
        agree[k] = picks
    write_tabular("s3_selection.tex", ["hyperparameter", "released", "lowest MAE", "average rank",
                                       r"highest $\rho_\mathrm{all}$", r"highest $\rho_\mathrm{cs}$"], sel,
                  "@{}lccccc@{}")
    V["NTrainings"] = str(len(res))
    V["TrainMinutes"] = f"{sum(float(re.search(r'wall_seconds=([\d.]+)', run(n, c, s))[1]) for n, c in configs for s in SEEDS) / 60:.0f}"
    V["DSixtyFourAllRho"] = f"{m.all_rho['hidden=64'] - m.all_rho['released']:+.3f}"
    V["DSixtyFourCsRho"] = f"{m.cs_rho['hidden=64'] - m.cs_rho['released']:+.3f}"
    V["DSixtyFourMae"] = f"{m.mae['hidden=64'] - m.mae['released']:+.3f}"

    # ------------------------------------------------------------ epochs of the released configuration
    c = curves[curves.setting == "released"].groupby("epoch")[["all_rho", "cs_rho", "mae"]]
    cm, cs = c.mean(), c.std(ddof=1)
    write_tabular("s3_epochs.tex", ["epoch", r"$\rho_\mathrm{all}$", r"$\rho_\mathrm{cs}$", "MAE"],
                  [[str(e), pm(cm.all_rho[e], cs.all_rho[e]), pm(cm.cs_rho[e], cs.cs_rho[e]),
                    pm(cm.mae[e], cs.mae[e])] for e in cm.index], "@{}rccc@{}")

    # ------------------------------------------------------------ plot
    fig, axes = plt.subplots(1, len(GRID), figsize=(18, 3.3))
    for ax, (k, vals) in zip(axes, GRID.items()):
        names = [("released" if v == BASE[k] else f"{k}={v:g}") for v in vals]
        sub = res[res.setting.isin(names)].assign(x=lambda d: d.setting.map(dict(zip(names, vals))))
        sub = sub[sub.x > 0] if k == "abs_weight" else sub
        for s, ss in sub.groupby("seed"):
            ss = ss.sort_values("x")
            ax.plot(ss.x, ss.mae, "o-", alpha=0.5, label=f"seed {s}")
        mean = sub.groupby("x").mae.mean()
        ax.plot(mean.index, mean.values, "k-", lw=2, label="mean")
        ax.axvline(BASE[k], color="gray", ls=":")
        ax.set(xlabel={"abs_weight": "w_abs", "lr": "learning rate", "hidden": "D", "layers": "L",
                       "epochs": "epochs", "batch_solutes": "solutes per batch"}[k],
               xscale="log" if k == "lr" else "linear")
    axes[0].set_ylabel("validation MAE / log units")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    savefig(fig, "s3_hyperparameters.pdf")
    V.write()


if __name__ == "__main__":
    main()
