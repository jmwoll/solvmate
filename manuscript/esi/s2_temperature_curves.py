"""ESI Section S2: temperature curves in BigSolDB 2.2.

Same analysis as manuscript/notebooks/bigsoldb_temperature_curves.ipynb, as a script. A curve is
the set of measurements of one (solute SMILES, solvent SMILES) combination with at least six
measurements spanning at least 30 K. Each curve is fitted by ordinary least squares with
  linear in T     a + b T
  van 't Hoff     A + B phi1(T),             phi1 = 1000/T0 - 1000/T
  Apelblat        A + B phi1(T) + C phi2(T), phi2 = 50 [ln(T/T0) + T0/T - 1]   (T0 = 298.15 K)

Writes s2_summary.tex, s2_residuals.tex, s2_groups.tex, s2_apelblat.tex, the figures
s2_distributions.pdf, s2_solvent_dH.pdf, s2_residuals.pdf, s2_gallery.pdf, s2_apelblat.pdf, the
values file, and data/s2_curve_fits.csv, data/s2_apelblat_vs_vanthoff_by_form.csv.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from common import (BLUE, DATA_OUT, GRAY, GREEN, LN10_R_KJ, ORANGE, T0, Values, bigsoldb, fmt, savefig,
                    tex_escape, write_tabular)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
V = Values("SIb", "s2_temperature_curves.py")
KEY = ["SMILES_Solute", "SMILES_Solvent"]
q = lambda s, p: float(np.nanpercentile(s, p))


def phi1(T): return 1000 / T0 - 1000 / T
def phi2(T): return 50 * (np.log(T / T0) + T0 / T - 1)


DESIGNS = {
    "linear in T": lambda T: np.column_stack([np.ones_like(T), T - T0]),
    "van 't Hoff": lambda T: np.column_stack([np.ones_like(T), phi1(T)]),
    "Apelblat": lambda T: np.column_stack([np.ones_like(T), phi1(T), phi2(T)]),
}
N_PARAMS = {"linear in T": 2, "van 't Hoff": 2, "Apelblat": 3}
COLOURS = {"linear in T": GRAY, "van 't Hoff": BLUE, "Apelblat": GREEN}


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def select_curves(df, key):
    ok = df.groupby(key)["T"].agg(lambda t: len(t) >= 6 and t.max() - t.min() >= 30)
    return df.set_index(key).loc[ok[ok].index].reset_index()


def fit_curve(c):
    T, y = c["T"].to_numpy(), c["logS"].to_numpy()
    sst = ((y - y.mean()) ** 2).sum()
    out = {"n": len(c), "T_min": T.min(), "T_max": T.max(),
           "solute_name": c["Compound_Name"].iloc[0], "solvent": c["Solvent"].iloc[0]}
    for name, X in DESIGNS.items():
        beta, r = ols(X(T), y)
        out[f"R2 | {name}"] = 1 - (r ** 2).sum() / sst if sst > 0 else np.nan
        out[f"rmse | {name}"] = np.sqrt((r ** 2).sum() / (len(r) - N_PARAMS[name]))
        e = r[np.argsort(T)]
        out[f"DW | {name}"] = (np.diff(e) ** 2).sum() / (e ** 2).sum() if (e ** 2).sum() > 0 else np.nan
        if name == "linear in T":
            out["slope_per_10K"] = 10 * beta[1]
        if name == "van 't Hoff":
            out["A_logS_298"], out["B"], out["dH_sol_kJ"] = beta[0], beta[1], LN10_R_KJ * beta[1]
        if name == "Apelblat":
            out["C_apelblat"] = beta[2]
    return pd.Series(out)


def main():
    df = bigsoldb()
    curves = select_curves(df, KEY)
    fits = curves.groupby(KEY).apply(fit_curve, include_groups=False).reset_index()
    fits.drop(columns=[c for c in fits if c.startswith("DW")]).to_csv(
        DATA_OUT / "s2_curve_fits.csv", index=False, float_format="%.6g")
    print(f"  {len(fits):,} curves, {len(curves):,} measurements")

    # ---------------------------------------------------------------- summary
    V["NCurves"] = f"{len(fits):,}"
    V["NObs"] = f"{len(curves):,}"
    summary = [
        ("curves (solute--solvent pairs, $\\geq$6 points, $\\geq$30\\,K)", f"{len(fits):,}"),
        ("measurements in curves", f"{len(curves):,}"),
        ("median number of points per curve", f"{fits.n.median():.0f}"),
        ("median temperature span / K", f"{(fits.T_max - fits.T_min).median():.0f}"),
        ("median $\\Delta H_\\mathrm{sol}$ (10th--90th percentile) / kJ\\,mol$^{-1}$",
         f"{q(fits.dH_sol_kJ, 50):.1f} ({q(fits.dH_sol_kJ, 10):.1f}--{q(fits.dH_sol_kJ, 90):.1f})"),
        ("median $\\Delta\\log S$ per 10\\,K", fmt(q(fits.slope_per_10K, 50), 3)),
        ("corresponding solubility factor per $+10$\\,K", fmt(10 ** q(fits.slope_per_10K, 50), 2)),
        ("retrograde curves (negative slope) / \\%", fmt(100 * (fits.slope_per_10K < 0).mean(), 1)),
        ("median $R^2$, $\\log S$ \\emph{vs.}\\ $T$", fmt(fits["R2 | linear in T"].median(), 4)),
        ("median $R^2$, $\\log S$ \\emph{vs.}\\ $1/T$ (van~'t~Hoff)", fmt(fits["R2 | van 't Hoff"].median(), 4)),
        ("median $R^2$, Apelblat", fmt(fits["R2 | Apelblat"].median(), 4)),
    ]
    write_tabular("s2_summary.tex", ["quantity", "value"], [[a, b] for a, b in summary], "@{}lr@{}")
    V["MedianDH"] = fmt(q(fits.dH_sol_kJ, 50), 1)
    V["SlopeTen"] = fmt(q(fits.slope_per_10K, 50), 2)
    V["Retro"] = fmt(100 * (fits.slope_per_10K < 0).mean(), 1)

    # ---------------------------------------------------------------- distributions
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    sns.histplot(fits.dH_sol_kJ.clip(-40, 120), bins=80, color=BLUE, ax=ax[0])
    for p, ls in [(10, ":"), (50, "-"), (90, ":")]:
        ax[0].axvline(q(fits.dH_sol_kJ, p), color="k", ls=ls, lw=1)
    ax[0].set(xlabel="apparent ΔH$_\\mathrm{sol}$ / kJ mol$^{-1}$ (clipped to [−40, 120])", ylabel="curves")
    sns.histplot(fits.slope_per_10K.clip(-0.2, 0.6), bins=80, color=GREEN, ax=ax[1])
    ax[1].axvline(0, color=ORANGE, lw=1.2, label=f"retrograde: {100 * (fits.slope_per_10K < 0).mean():.1f} %")
    ax[1].axvline(q(fits.slope_per_10K, 50), color="k", lw=1, label="median")
    ax[1].set(xlabel="Δ log$_{10}$ S per 10 K", ylabel="curves")
    ax[1].legend()
    for name in DESIGNS:
        sns.ecdfplot((1 - fits[f"R2 | {name}"]).clip(lower=1e-6), ax=ax[2], label=name, color=COLOURS[name])
    ax[2].set(xscale="log", xlabel="1 − R²", ylabel="fraction of curves")
    ax[2].legend()
    for a, l in zip(ax, "ABC"):
        a.set_title(l, loc="left", fontweight="bold")
    plt.tight_layout()
    savefig(fig, "s2_distributions.pdf")

    # ---------------------------------------------------------------- solvent dependence of dH
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
    counts = fits.solvent.value_counts()
    sub = fits[fits.solvent.isin(counts[counts >= 150].index)]
    order = sub.groupby("solvent").dH_sol_kJ.median().sort_values().index
    sns.boxplot(data=sub, x="solvent", y="dH_sol_kJ", order=order, color=BLUE, fliersize=0, ax=ax[0])
    ax[0].set(ylim=(-10, 80), xlabel="", ylabel="ΔH$_\\mathrm{sol}$ / kJ mol$^{-1}$")
    ax[0].tick_params(axis="x", rotation=60)
    per_solute = fits.groupby("SMILES_Solute").dH_sol_kJ.agg(["size", "min", "max"])
    per_solute = per_solute[per_solute["size"] >= 3]
    spread = per_solute["max"] - per_solute["min"]
    sns.histplot(spread.clip(upper=100), bins=50, color=GREEN, ax=ax[1])
    ax[1].axvline(spread.median(), color="k", lw=1, label=f"median {spread.median():.1f} kJ/mol")
    ax[1].set(xlabel="within-solute range of ΔH$_\\mathrm{sol}$ / kJ mol$^{-1}$", ylabel="solutes")
    ax[1].legend()
    for a, l in zip(ax, "AB"):
        a.set_title(l, loc="left", fontweight="bold")
    plt.tight_layout()
    savefig(fig, "s2_solvent_dH.pdf")
    V["NSolventsBox"] = str(len(order))
    V["NSolutesThree"] = f"{len(per_solute):,}"
    V["SpreadMedian"] = fmt(spread.median(), 1)

    # ---------------------------------------------------------------- residuals
    def residual_table(c):
        c = c.sort_values("T")
        T, y = c["T"].to_numpy(), c["logS"].to_numpy()
        out = {"pos": 2 * (T - T.min()) / (T.max() - T.min()) - 1}
        for name, X in DESIGNS.items():
            out[name] = ols(X(T), y)[1]
        return pd.DataFrame(out)

    res = curves.groupby(KEY).apply(residual_table, include_groups=False).reset_index(level=KEY)
    rows = [[tex_escape(n), str(N_PARAMS[n]), fmt(fits[f"rmse | {n}"].median(), 4),
             fmt(fits[f"rmse | {n}"].quantile(.9), 4), fmt(fits[f"DW | {n}"].median(), 2)] for n in DESIGNS]
    write_tabular("s2_residuals.tex", ["model", "parameters", "median RMSE", "90th pct.\\ RMSE",
                                       "median Durbin--Watson"], rows, "@{}lrrrr@{}")
    V["RmseVh"] = fmt(fits["rmse | van 't Hoff"].median(), 4)
    V["RmseAp"] = fmt(fits["rmse | Apelblat"].median(), 4)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for name, col in COLOURS.items():
        sns.ecdfplot(fits[f"rmse | {name}"].clip(lower=1e-5), ax=ax[0], color=col,
                     label=f"{name} (median {fits[f'rmse | {name}'].median():.4f})")
    ax[0].set(xscale="log", xlabel="per-curve residual RMSE / log units", ylabel="fraction of curves")
    ax[0].legend(fontsize=9)
    bins = np.linspace(-1, 1, 11)
    res["pos_bin"] = pd.cut(res["pos"], bins, include_lowest=True)
    centres = 0.5 * (bins[1:] + bins[:-1])
    for name, col in COLOURS.items():
        g = res.groupby("pos_bin", observed=False)[name]
        ax[1].errorbar(centres, g.mean().to_numpy(), yerr=1.96 * (g.std() / np.sqrt(g.size())).to_numpy(),
                       color=col, marker="o", ms=4, capsize=2, label=name)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="relative position in the measured T range", ylabel="mean residual / log units")
    ax[1].legend(fontsize=9)
    for name, col in COLOURS.items():
        sns.kdeplot(fits[f"DW | {name}"].clip(0, 4), ax=ax[2], color=col, label=name, cut=0)
    ax[2].axvline(2, color="k", lw=0.8, ls=":")
    ax[2].set(xlabel="Durbin–Watson statistic (2 = random residuals)", ylabel="density")
    ax[2].legend(fontsize=9)
    for a, l in zip(ax, "ABC"):
        a.set_title(l, loc="left", fontweight="bold")
    plt.tight_layout()
    savefig(fig, "s2_residuals.pdf")

    # ---------------------------------------------------------------- curves violating the straight line
    meta = curves.groupby(KEY).agg(n_forms=("solid_form_label", lambda s: s.fillna("(none)").nunique()),
                                   n_sources=("Source", "nunique"))
    meta = meta.join(fits.set_index(KEY)[["rmse | van 't Hoff"]])
    rows = [["all curves", f"{len(meta):,}", fmt(meta["rmse | van 't Hoff"].median(), 4)],
            ["more than one solid form in the curve", f"{(meta.n_forms > 1).sum():,}",
             fmt(meta.loc[meta.n_forms > 1, "rmse | van 't Hoff"].median(), 4)],
            ["more than one source in the curve", f"{(meta.n_sources > 1).sum():,}",
             fmt(meta.loc[meta.n_sources > 1, "rmse | van 't Hoff"].median(), 4)]]
    write_tabular("s2_groups.tex", ["curves", "number", "median van~'t~Hoff RMSE"], rows, "@{}lrr@{}")
    V["NMixedForms"] = f"{(meta.n_forms > 1).sum():,}"
    V["NMultiSource"] = f"{(meta.n_sources > 1).sum():,}"

    examples = [("Rivaroxaban", "acetone", "solid_form_label", "1  mixed solid forms"),
                ("Rivaroxaban", "acetonitrile", "solid_form_label", "1  mixed solid forms"),
                ("Chrysin", "water", "Source", "2  disagreeing sources"),
                ("L-valine", "acetone", "Source", "2  disagreeing sources"),
                ("Ethylene glycol monostearate", "cyclohexane", None, "3  outlier"),
                ("Benzothiazolium tetrafluoroborate", "isobutanol", None, "4  genuine curvature"),
                ("2,4-dinitro-L-phenylalanine", "n-propanol", None, "4  genuine curvature"),
                ("Triadimefon", "cyclohexane", None, "4  curvature, ΔCp < 0 (unusual)")]
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), gridspec_kw={"height_ratios": [2, 1, 2, 1]})
    for k, (name, solvent, colour_by, title) in enumerate(examples):
        ax_fit, ax_res = axes[2 * (k // 4), k % 4], axes[2 * (k // 4) + 1, k % 4]
        c = curves[(curves.Compound_Name == name) & (curves.Solvent == solvent)].sort_values("T")
        T, y = c["T"].to_numpy(), c["logS"].to_numpy()
        Tg = np.linspace(T.min(), T.max(), 200)
        for model in ["van 't Hoff", "Apelblat"]:
            X = DESIGNS[model]
            beta, r = ols(X(T), y)
            rmse = np.sqrt((r ** 2).sum() / (len(r) - N_PARAMS[model]))
            ax_fit.plot(Tg - 273.15, X(Tg) @ beta, color=COLOURS[model], lw=1.6, label=f"{model}: RMSE {rmse:.3f}")
            ax_res.plot(T - 273.15, r, "o-", ms=3, lw=0.8, color=COLOURS[model])
        if colour_by:
            labels = c[colour_by].fillna("(none)").astype(str)
            for lab, sub in c.assign(_lab=labels).groupby("_lab"):
                ax_fit.scatter(sub["T"] - 273.15, sub["logS"], s=16, zorder=3,
                               label=lab if len(lab) < 28 else lab[:25] + "…")
        else:
            ax_fit.scatter(T - 273.15, y, s=16, color="k", zorder=3)
        ax_res.axhline(0, color="k", lw=0.8)
        ax_fit.set_title(f"group {title}\n{name[:30]} in {solvent}", fontsize=9.5)
        ax_fit.legend(fontsize=7)
        ax_fit.set_ylabel("log$_{10}$ S")
        ax_res.set(xlabel="T / °C", ylabel="residual")
    plt.tight_layout()
    savefig(fig, "s2_gallery.pdf")

    # ---------------------------------------------------------------- Apelblat curvature, form-split curves
    key_f = KEY + ["form"]
    curves_f = select_curves(df.assign(form=df["solid_form_label"].fillna("(none)")), key_f)
    dcp_per_c = 50 * np.log(10) * 8.314462618

    def apelblat_vs_vh(c):
        T, y = c["T"].to_numpy(), c["logS"].to_numpy()
        n = len(y)
        Xv, Xa = DESIGNS["van 't Hoff"](T), DESIGNS["Apelblat"](T)
        _, rv = ols(Xv, y)
        ba, ra = ols(Xa, y)
        sse_v, sse_a = (rv ** 2).sum(), (ra ** 2).sum()
        cov_a = sse_a / (n - 3) * np.linalg.pinv(Xa.T @ Xa)
        F = (sse_v - sse_a) / (sse_a / (n - 3)) if sse_a > 0 else np.inf
        aicc = lambda sse, k: n * np.log(max(sse, 1e-300) / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
        out = {"n": n, "span_K": T.max() - T.min(), "rmse_vh": np.sqrt(sse_v / (n - 2)),
               "rmse_ap": np.sqrt(sse_a / (n - 3)), "p_F": stats.f.sf(F, 1, n - 3),
               "aicc_vh": aicc(sse_v, 2), "aicc_ap": aicc(sse_a, 3) if n > 4 else np.nan,
               "B": ba[1], "C": ba[2], "dCp": dcp_per_c * ba[2], "se_dCp": dcp_per_c * np.sqrt(cov_a[2, 2]),
               "extrap_vh": np.nan, "extrap_ap": np.nan,
               "name": c["Compound_Name"].iloc[0], "solvent": c["Solvent"].iloc[0]}
        uT = np.unique(T)
        if len(uT) >= 8:
            train, test = T < uT[-2], T >= uT[-2]
            for model, k in [("van 't Hoff", "extrap_vh"), ("Apelblat", "extrap_ap")]:
                beta, _ = ols(DESIGNS[model](T[train]), y[train])
                out[k] = np.abs(y[test] - DESIGNS[model](T[test]) @ beta).mean()
        return pd.Series(out)

    ap = curves_f.groupby(key_f).apply(apelblat_vs_vh, include_groups=False).reset_index()
    ap.to_csv(DATA_OUT / "s2_apelblat_vs_vanthoff_by_form.csv", index=False, float_format="%.6g")
    ext = ap.dropna(subset=["extrap_vh"])
    pct = lambda x: fmt(100 * x, 1)
    rows = [
        ["form-split curves", f"{len(ap):,}"],
        ["median RMSE, van~'t~Hoff / Apelblat", f"{ap.rmse_vh.median():.4f} / {ap.rmse_ap.median():.4f}"],
        ["curvature significant, nested $F$-test $p < 0.05$ / $p < 0.001$ (\\%)",
         f"{pct((ap.p_F < 0.05).mean())} / {pct((ap.p_F < 0.001).mean())}"],
        ["AICc prefers Apelblat (\\%)", pct((ap.aicc_ap < ap.aicc_vh).mean())],
        ["extrapolation test: curves with $\\geq$8 temperatures", f"{len(ext):,}"],
        ["extrapolation MAE, median van~'t~Hoff / Apelblat",
         f"{ext.extrap_vh.median():.4f} / {ext.extrap_ap.median():.4f}"],
        ["extrapolation MAE, 90th percentile van~'t~Hoff / Apelblat",
         f"{ext.extrap_vh.quantile(.9):.4f} / {ext.extrap_ap.quantile(.9):.4f}"],
        ["Apelblat extrapolates better (\\%)", pct((ext.extrap_ap < ext.extrap_vh).mean())],
        ["Apelblat worse / better by more than 0.1 log units (curves)",
         f"{int((ext.extrap_ap - ext.extrap_vh > 0.1).sum())} / {int((ext.extrap_vh - ext.extrap_ap > 0.1).sum())}"],
        ["$\\Delta C_p > 0$ (\\%)", pct((ap.dCp > 0).mean())],
        ["median $\\Delta C_p$ (median standard error) / J\\,mol$^{-1}$\\,K$^{-1}$",
         f"{ap.dCp.median():.0f} ({ap.se_dCp.median():.0f})"],
        ["$|\\Delta C_p| > 1000$\\,J\\,mol$^{-1}$\\,K$^{-1}$ (\\%)", pct((ap.dCp.abs() > 1000).mean())],
    ]
    write_tabular("s2_apelblat.tex", ["quantity", "value"], rows, "@{}lr@{}")
    V["NCurvesForm"] = f"{len(ap):,}"
    V["AiccPct"] = pct((ap.aicc_ap < ap.aicc_vh).mean())
    V["ExtrapPct"] = pct((ext.extrap_ap < ext.extrap_vh).mean())

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    lim = (1e-4, 3)
    ax[0].scatter(ext.extrap_vh.clip(*lim), ext.extrap_ap.clip(*lim), s=4, alpha=0.3, color=GREEN)
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xscale="log", yscale="log", xlim=lim, ylim=lim,
              xlabel="van 't Hoff extrapolation MAE", ylabel="Apelblat extrapolation MAE")
    ax[0].text(2e-4, 1, f"below diagonal: Apelblat better\n({pct((ext.extrap_ap < ext.extrap_vh).mean())} % of curves)",
               fontsize=9)
    sig = ap.p_F < 0.001
    sns.histplot(ap.loc[~sig, "dCp"].clip(-2000, 2000), bins=80, color=GRAY, ax=ax[1], label="p ≥ 0.001")
    sns.histplot(ap.loc[sig, "dCp"].clip(-2000, 2000), bins=80, color=GREEN, ax=ax[1], label="p < 0.001")
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set(xlabel="ΔC$_p$ of solution / J mol$^{-1}$ K$^{-1}$ (clipped to ±2000)", ylabel="curves")
    ax[1].legend(fontsize=9)
    span_bins = pd.cut(ap.span_K, [30, 40, 50, 60, 80, 400])
    frac = ap.groupby(span_bins, observed=True).p_F.apply(lambda p: (p < 0.001).mean())
    gain = ap.groupby(span_bins, observed=True).apply(lambda d: (d.rmse_vh / d.rmse_ap).median(),
                                                      include_groups=False)
    ax[2].bar(range(len(frac)), frac.values, color=GREEN)
    ax[2].set_xticks(range(len(frac)), [str(i) for i in frac.index], rotation=20)
    ax[2].set(xlabel="temperature span of the curve / K", ylabel="fraction with p < 0.001")
    for i, g in enumerate(gain.values):
        ax[2].text(i, frac.values[i] + 0.01, f"×{g:.1f}", ha="center", fontsize=9)
    for a, l in zip(ax, "ABC"):
        a.set_title(l, loc="left", fontweight="bold")
    plt.tight_layout()
    savefig(fig, "s2_apelblat.pdf")
    V.write()


if __name__ == "__main__":
    main()
