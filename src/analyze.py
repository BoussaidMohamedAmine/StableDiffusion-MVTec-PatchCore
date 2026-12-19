"""Analyse : agrégats, bootstrap apparié + règle de décision, typologie des
erreurs, figures et tableaux LaTeX (results/tableaux_latex/). Lit uniquement results/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (CFG, FIGURES, RESULTS, ROOT, eval_samples, get_splits, load_mask,  # noqa: E402
                        load_rgb, real_train_samples, synth_samples)
from src import metrics as M  # noqa: E402

CATS = CFG["data"]["categories"]
SEEDS = CFG["seeds"]
GEN = ROOT / "results" / "tableaux_latex"
B = CFG["metrics"]["bootstrap_resamples"]
MAIN = ["R1_reel", "R2_aug_classique", "R3_synthetique"]
LAB = {"abl_patchcore_seul": "PatchCore seul", "R1_reel": "R1 réel",
       "R2_aug_classique": "R2 aug. classique", "R3_synthetique": "R3 synthétique",
       "abl_synthetique_seul": "Synthétique seul", "abl_dose_30": "R1 + 30 synth.",
       "abl_dose_60": "R1 + 60 synth.", "abl_temoin_inpainting": "Témoin inpainting",
       "abl_sans_quasi_dupliques": "R3 sans quasi-dupl.",
       "abl_tete_seule_R1_reel": "Tête seule R1", "abl_tete_seule_R2_aug_classique": "Tête seule R2",
       "abl_tete_seule_R3_synthetique": "Tête seule R3",
       "posthoc_synth_visibles": "R1 + synth. visibles (post hoc)"}
GLOBAL_TYPES = {"cable_swap", "missing_cable", "missing_wire", "misplaced", "combined"}
COL = {"abl_patchcore_seul": "#9e9e9e", "R1_reel": "#4c72b0", "R2_aug_classique": "#dd8452",
       "R3_synthetique": "#55a868"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def pm(m, s):
    return "--" if pd.isna(m) else f"{m:.3f} $\\pm$ {s:.3f}"


# --------------------------------------------------------------------------
def summary(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["categorie", "config", "subset"])[["auroc_image", "auroc_pixel", "aupro"]]
    s = g.agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def load_raw(cat, config, seed):
    z = np.load(RESULTS / "raw" / f"{cat}_{config}_{seed}.npz")
    H = {"hn": z["hn"].astype(float), "ha": z["ha"].astype(float), "hc": z["hc"].astype(float),
         "owner": z["owner"]}
    return z["scores"], z["labels"], z["groups"], H


_BOOT: dict = {}


def boot_vec(cat, config, seed, subset, W):
    key = (cat, config, seed, subset)
    if key not in _BOOT:
        s, y, g, H = load_raw(cat, config, seed)
        sel = np.ones(len(s), bool) if subset == "all" else np.isin(g, ["good", subset])
        res = [M.compute(s, y, H, sel, w) for w in W]
        _BOOT[key] = {m: np.array([r[m] for r in res]) for m in ("auroc_image", "aupro")}
    return _BOOT[key]


def comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    pairs = [("R3_synthetique", "R2_aug_classique"), ("R3_synthetique", "R1_reel"),
             ("R2_aug_classique", "R1_reel"), ("R1_reel", "abl_patchcore_seul"),
             ("abl_temoin_inpainting", "R1_reel"), ("R3_synthetique", "abl_temoin_inpainting"),
             ("abl_sans_quasi_dupliques", "R3_synthetique"),
             ("posthoc_synth_visibles", "R1_reel"), ("abl_synthetique_seul", "abl_patchcore_seul")]
    have = set(runs["config"])
    rows = []
    for cat in CATS:
        n = len(np.load(RESULTS / "raw" / f"{cat}_R1_reel_{SEEDS[0]}.npz")["scores"])
        W = M.bootstrap_weights(n, B, seed=123)
        for a, b in pairs:
            if a not in have or b not in have:
                continue
            for subset in ("rare", "known", "all"):
                for m in ("auroc_image", "aupro"):
                    pa = runs[(runs.categorie == cat) & (runs.config == a) & (runs.subset == subset)].set_index("seed")[m]
                    pb = runs[(runs.categorie == cat) & (runs.config == b) & (runs.subset == subset)].set_index("seed")[m]
                    d_seed = (pa - pb).dropna()
                    bd = np.mean([boot_vec(cat, a, s, subset, W)[m] - boot_vec(cat, b, s, subset, W)[m]
                                  for s in SEEDS], axis=0)
                    lo, hi = np.nanpercentile(bd, [2.5, 97.5])
                    mean, sd = float(d_seed.mean()), float(d_seed.std(ddof=1))
                    gain = mean > 0 and lo > 0 and abs(mean) > sd
                    perte = mean < 0 and hi < 0 and abs(mean) > sd
                    rows.append({"categorie": cat, "comparaison": f"{a} - {b}", "subset": subset,
                                 "metrique": m, "delta_moyen": mean, "std_graines": sd,
                                 "ic95_bas": lo, "ic95_haut": hi,
                                 "gain_relatif_pct": 100 * mean / float(pb.mean()),
                                 "verdict": "gain" if gain else ("perte" if perte else "non significatif")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def per_type_auroc() -> pd.DataFrame:
    rows = []
    for cat in CATS:
        sp = get_splits()[cat]
        for cfg in ["abl_patchcore_seul"] + MAIN:
            for seed in SEEDS:
                p = RESULTS / "predictions" / f"{cat}_{cfg}_{seed}.csv"
                if not p.exists():
                    continue
                d = pd.read_csv(p)
                good = d[d.type == "good"].score.values
                for t in sorted(set(d.type) - {"good"}):
                    s = d[d.type == t].score.values
                    y = np.r_[np.ones(len(s)), np.zeros(len(good))]
                    rows.append({"categorie": cat, "config": cfg, "seed": seed, "type": t,
                                 "groupe": "rare" if t in sp["rare_types"] else "connu",
                                 "n": len(s), "auroc": roc_auc_score(y, np.r_[s, good])})
    return pd.DataFrame(rows)


def error_typology() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, flips = [], []
    for cat in CATS:
        for seed in SEEDS:
            ds = {c: pd.read_csv(RESULTS / "predictions" / f"{cat}_{c}_{seed}.csv") for c in MAIN}
            for c, d in ds.items():
                d = d.copy()
                d["portee"] = np.where(d.type.isin(GLOBAL_TYPES), "global", "local")
                d["surface"] = pd.cut(d.surface_gt_pct, [-1, 0, 0.5, 2, 100],
                                      labels=["normal", "<0,5 %", "0,5-2 %", ">2 %"])
                dd = d[d.label == 1]
                for col in ("groupe", "type", "portee", "surface"):
                    for k, v in dd.groupby(col, observed=True):
                        rows.append({"categorie": cat, "seed": seed, "config": c, "axe": col,
                                     "valeur": str(k), "n": len(v), "taux_manques": float((~v.detecte).mean())})
                g = d[d.label == 0]
                rows.append({"categorie": cat, "seed": seed, "config": c, "axe": "faux_positifs",
                             "valeur": "good", "n": len(g), "taux_manques": float(g.detecte.mean())})
            a, b = ds["R1_reel"], ds["R3_synthetique"]
            m = (a.label == 1)
            for kind, cond in (("recupere_par_R3", m & ~a.detecte & b.detecte),
                               ("perdu_par_R3", m & a.detecte & ~b.detecte)):
                for _, r in a[cond].iterrows():
                    flips.append({"categorie": cat, "seed": seed, "evenement": kind,
                                  "image": Path(r.image).parent.name + "/" + Path(r.image).name,
                                  "groupe": r.groupe, "surface_gt_pct": r.surface_gt_pct})
    return pd.DataFrame(rows), pd.DataFrame(flips)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_main(summ):
    cfgs = ["abl_patchcore_seul"] + MAIN
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, (m, title) in zip(axes, [("auroc_image", "AUROC image — types rares"),
                                     ("aupro", "AUPRO — types rares")]):
        x = np.arange(len(CATS))
        for k, c in enumerate(cfgs):
            s = summ[(summ.config == c) & (summ.subset == "rare")].set_index("categorie").reindex(CATS)
            ax.bar(x + (k - 1.5) * 0.2, s[f"{m}_mean"], 0.2, yerr=s[f"{m}_std"], capsize=2,
                   color=COL[c], label=LAB[c])
        lo = np.nanmin(summ[(summ.subset == "rare") & summ.config.isin(cfgs)][f"{m}_mean"])
        ax.set_ylim(max(0, lo - 0.05), 1.0)
        ax.set_xticks(x, CATS)
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=4, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / "fig_resultats_rares.png", dpi=200)
    plt.close(fig)


def fig_forest(comp):
    sel = comp[(comp.subset == "rare") & comp.comparaison.isin(
        ["R3_synthetique - R2_aug_classique", "R3_synthetique - R1_reel", "R2_aug_classique - R1_reel"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    names = {"R3_synthetique - R2_aug_classique": "R3 − R2", "R3_synthetique - R1_reel": "R3 − R1",
             "R2_aug_classique - R1_reel": "R2 − R1"}
    for ax, m in zip(axes, ["auroc_image", "aupro"]):
        d = sel[sel.metrique == m].reset_index(drop=True)
        labels = [f"{r.categorie} · {names[r.comparaison]}" for r in d.itertuples()]
        y = np.arange(len(d))[::-1]
        colors = ["#55a868" if v == "gain" else "#c44e52" if v == "perte" else "#7f7f7f" for v in d.verdict]
        for yi, r, col in zip(y, d.itertuples(), colors):
            ax.errorbar([r.delta_moyen], [yi], xerr=[[r.delta_moyen - r.ic95_bas], [r.ic95_haut - r.delta_moyen]],
                        fmt="o", color=col, ms=3.5, capsize=2)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_title(f"Δ {'AUROC image' if m == 'auroc_image' else 'AUPRO'} (types rares)")
    fig.text(0.5, 0.01, "IC 95 % bootstrap apparié ; vert = gain, rouge = perte, gris = non significatif",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig_deltas_ic95.png", dpi=200)
    plt.close(fig)


def fig_dose(summ):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    dose = [("R1_reel", 0), ("abl_dose_30", 30), ("abl_dose_60", 60), ("R3_synthetique", 120)]
    for ax, m in zip(axes, ["auroc_image", "aupro"]):
        for cat in CATS:
            s = summ[(summ.categorie == cat) & (summ.subset == "rare")].set_index("config")
            mu = [s.loc[c, f"{m}_mean"] for c, _ in dose]
            sd = [s.loc[c, f"{m}_std"] for c, _ in dose]
            ax.errorbar([n for _, n in dose], mu, yerr=sd, marker="o", capsize=2, label=cat)
        ax.set_xlabel("Nombre de défauts synthétiques ajoutés")
        ax.set_title(("AUROC image" if m == "auroc_image" else "AUPRO") + " — types rares")
        ax.set_xticks([0, 30, 60, 120])
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_dose_reponse.png", dpi=200)
    plt.close(fig)


def fig_distances():
    d = pd.read_csv(RESULTS / "distances_plus_proche_voisin.csv")
    gm = pd.read_csv(RESULTS / "generative_metrics.csv")
    fig, axes = plt.subplots(1, len(CATS), figsize=(7.2, 2.3), squeeze=False)
    axes = axes[0]
    for ax, cat in zip(axes, CATS):
        dc = d[d.categorie == cat]
        tau = dc.tau.iloc[0]
        bins = np.linspace(0, max(dc.d1.max(), tau) * 1.05, 30)
        ax.hist(dc[dc.image == "reel_ref"].d1, bins, alpha=0.6, density=True, label="réel tenu à l'écart", color="#4c72b0")
        ax.hist(dc[dc.image != "reel_ref"].d1, bins, alpha=0.6, density=True, label="synthétique", color="#55a868")
        ax.axvline(tau, color="#c44e52", ls="--", lw=1, label="seuil τ (5e centile réel)")
        aug = gm[(gm.categorie == cat) & (gm.ensemble == "aug")].taux_quasi_dup_tau.mean()
        syn = gm[(gm.categorie == cat) & (gm.ensemble == "synth")].taux_quasi_dup_tau.mean()
        ax.set_title(f"{cat}\nquasi-dup. : synth {100 * syn:.0f} % | aug {100 * aug:.0f} %", fontsize=8)
    fig.supxlabel("distance cosinus DINOv2 au plus proche défaut réel connu (découpes)", fontsize=8)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_distances_duplication.png", dpi=200)
    plt.close(fig)


def _zoom_box(mask, side=64):
    ys, xs = np.where(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0, x0 = int(np.clip(cy - side // 2, 0, 256 - side)), int(np.clip(cx - side // 2, 0, 256 - side))
    return y0, x0, side


def _zoom(img, mask, out=96):
    y0, x0, side = _zoom_box(mask)
    return img.crop((x0, y0, x0 + side, y0 + side)).resize((out, out), Image.Resampling.NEAREST)


def _contour(ax, mask):
    """Contour du masque (sans masquer les pixels générés)."""
    ax.contour(mask.astype(float), levels=[0.5], colors="red", linewidths=0.8, linestyles="--")


def fig_examples():
    """Exemple REPRÉSENTATIF (écart dans le masque le plus proche de la médiane de la catégorie)."""
    cols = ["source normale", "synthétique\n« défaut » demandé", "zoom source", "zoom « défaut »",
            "zoom témoin\n« surface intacte »", "réel connu", "réel rare"]
    fig, axes = plt.subplots(len(CATS), len(cols), figsize=(7.2, 1.3 * len(CATS)), squeeze=False)
    for i, cat in enumerate(CATS):
        ss = synth_samples(cat, SEEDS[0], "defaut")
        tt = synth_samples(cat, SEEDS[0], "temoin")
        ec = np.array([s.meta["ecart_moyen_masque"] for s in ss])
        k = int(np.argmin(np.abs(ec - np.median(ec))))
        s, tm = ss[k], tt[k]
        m = load_mask(s.mask_path)
        base = load_rgb(ROOT / CFG["data"]["root"] / cat / "train" / "good" / s.meta["base"])
        syn, tem = load_rgb(s.path), load_rgb(tm.path)
        rk = real_train_samples(cat)[0]
        rr = [e for e in eval_samples(cat) if e.group == "rare"][0]
        y0, x0, side = _zoom_box(m)
        mz = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).crop((x0, y0, x0 + side, y0 + side))
                        .resize((96, 96), Image.Resampling.NEAREST)) > 127
        ims = [base, syn, _zoom(base, m), _zoom(syn, m), _zoom(tem, m),
               load_rgb(rk.path), load_rgb(rr.path)]
        for j, im in enumerate(ims):
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            for sp in axes[i, j].spines.values():
                sp.set_visible(False)
            if j == 1:
                _contour(axes[i, j], m)
            elif j in (2, 3, 4):
                _contour(axes[i, j], mz)
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=6.5)
        axes[i, 0].set_ylabel(f"{cat}\n(écart {ec[k]:.1f})", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "fig_exemples.png", dpi=200)
    plt.close(fig)


def fig_errors(typ):
    t = typ[(typ.axe == "type")].groupby(["categorie", "valeur", "config"]).taux_manques.mean().unstack("config")
    t = t[MAIN]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(t))
    for k, c in enumerate(MAIN):
        ax.bar(x + (k - 1) * 0.27, 100 * t[c], 0.27, color=COL[c], label=LAB[c])
    rare = {(c, r) for c in CATS for r in get_splits()[c]["rare_types"]}
    ax.set_xticks(x, [f"{v}{' *' if (c, v) in rare else ''}" for c, v in t.index], rotation=60, ha="right", fontsize=6.5)
    ax.set_ylabel("% de défauts manqués")
    ax.set_title("Défauts manqués par type (seuil = 99e centile normal de validation ; * = type rare)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_erreurs_par_type.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tableaux LaTeX
# --------------------------------------------------------------------------
def tex_main(summ):
    cfgs = ["abl_patchcore_seul"] + MAIN
    L = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Cat. & Régime & AUROC img & AUROC pix & AUPRO \\", r"\midrule"]
    for cat in CATS:
        for c in cfgs:
            r = summ[(summ.categorie == cat) & (summ.config == c) & (summ.subset == "rare")].iloc[0]
            L.append(f"{cat if c == cfgs[0] else ''} & {LAB[c]} & {pm(r.auroc_image_mean, r.auroc_image_std)}"
                     f" & {pm(r.auroc_pixel_mean, r.auroc_pixel_std)} & {pm(r.aupro_mean, r.aupro_std)} \\\\")
        L.append(r"\midrule" if cat != CATS[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def tex_known_all(summ):
    L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Cat. & Régime & \multicolumn{2}{c}{Types connus} & \multicolumn{2}{c}{Tous} \\",
         r" & & AUROC img & AUPRO & AUROC img & AUPRO \\", r"\midrule"]
    for cat in CATS:
        for c in ["abl_patchcore_seul"] + MAIN:
            k = summ[(summ.categorie == cat) & (summ.config == c) & (summ.subset == "known")].iloc[0]
            a = summ[(summ.categorie == cat) & (summ.config == c) & (summ.subset == "all")].iloc[0]
            L.append(f"{cat if c == 'abl_patchcore_seul' else ''} & {LAB[c]} & {f3(k.auroc_image_mean)} & {f3(k.aupro_mean)}"
                     f" & {f3(a.auroc_image_mean)} & {f3(a.aupro_mean)} \\\\")
        L.append(r"\midrule" if cat != CATS[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def tex_comp(comp):
    names = {"R3_synthetique - R2_aug_classique": "R3 $-$ R2", "R3_synthetique - R1_reel": "R3 $-$ R1",
             "R2_aug_classique - R1_reel": "R2 $-$ R1"}
    d = comp[(comp.subset == "rare") & comp.comparaison.isin(names)]
    L = [r"\begin{tabular}{@{}llrrl@{}}", r"\toprule",
         r"Cat. & Comp. & $\Delta$ AUROC img [IC95] & $\Delta$ AUPRO [IC95] & Verdict (img / PRO) \\", r"\midrule"]
    for cat in CATS:
        for cmp_ in names:
            a = d[(d.categorie == cat) & (d.comparaison == cmp_) & (d.metrique == "auroc_image")].iloc[0]
            b = d[(d.categorie == cat) & (d.comparaison == cmp_) & (d.metrique == "aupro")].iloc[0]
            ab = {"gain": "gain", "perte": "perte", "non significatif": "n.s."}
            v = f"{ab[a.verdict]} / {ab[b.verdict]}"
            L.append(f"{cat if cmp_.startswith('R3_synthetique - R2') else ''} & {names[cmp_]} & "
                     f"{a.delta_moyen:+.3f} [{a.ic95_bas:+.3f}; {a.ic95_haut:+.3f}] & "
                     f"{b.delta_moyen:+.3f} [{b.ic95_bas:+.3f}; {b.ic95_haut:+.3f}] & {v} \\\\")
        L.append(r"\midrule" if cat != CATS[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def tex_ablations(summ):
    cfgs = [c for c in ["R3_synthetique", "abl_tete_seule_R3_synthetique", "abl_synthetique_seul",
                        "abl_dose_30", "abl_dose_60", "abl_sans_quasi_dupliques", "abl_temoin_inpainting",
                        "posthoc_synth_visibles", "abl_patchcore_seul"] if c in set(summ.config)]
    L = [r"\begin{tabular}{@{}l" + "cc" * len(CATS) + "@{}}", r"\toprule",
         "Configuration & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c}}}" for c in CATS) + r" \\",
         " & " + " & ".join(["AUROC & AUPRO"] * len(CATS)) + r" \\", r"\midrule"]
    for c in cfgs:
        cells = []
        for cat in CATS:
            r = summ[(summ.categorie == cat) & (summ.config == c) & (summ.subset == "rare")].iloc[0]
            cells += [f3(r.auroc_image_mean), f3(r.aupro_mean)]
        L.append(f"{LAB[c]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_gen():
    gm = pd.read_csv(RESULTS / "generative_metrics.csv")
    gm["ensemble"] = gm.ensemble.replace({"reel": "reel_K"})
    agg = gm.groupby(["categorie", "ensemble"]).mean(numeric_only=True).reset_index()
    names = {"reel_K": "Réels connus (K)", "aug": "R2 augmentés", "synth": "R3 synthétiques",
             "temoin": "Témoin inpainting"}
    L = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"Cat. & Ensemble & KID$\times$10$^3$ & FID$^\dagger$ & Couv. & Couv. rares & Quasi-dup. $\tau$ & Ratio $d_1/d_2$ \\",
         r"\midrule"]
    for cat in CATS:
        for e in ["reel_K", "aug", "synth", "temoin"]:
            r = agg[(agg.categorie == cat) & (agg.ensemble == e)]
            if r.empty:
                continue
            r = r.iloc[0]
            L.append(f"{cat if e == 'reel_K' else ''} & {names[e]} & {r.kid_x1000:.1f} & {r.fid_indicatif:.0f} & {r.coverage:.2f} & "
                     f"{r.coverage_rare:.2f} & {100 * r.taux_quasi_dup_tau:.0f} \\% & {100 * r.taux_ratio_gu:.0f} \\% \\\\")
        L.append(r"\midrule" if cat != CATS[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def tex_errors(typ):
    t = typ.groupby(["axe", "valeur", "config"]).agg(taux=("taux_manques", "mean")).reset_index()
    order = [("groupe", "known", "Types connus"), ("groupe", "rare", "Types rares"),
             ("portee", "local", "Défaut local"), ("portee", "global", "Défaut global/logique"),
             ("surface", "<0,5 %", "Surface $<$ 0,5 \\%"), ("surface", "0,5-2 %", "Surface 0,5--2 \\%"),
             ("surface", ">2 %", "Surface $>$ 2 \\%"), ("faux_positifs", "good", "Faux positifs (normaux)")]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Catégorie d'erreur & R1 & R2 & R3 \\", r"\midrule"]
    for axe, val, name in order:
        cells = []
        for c in MAIN:
            v = t[(t.axe == axe) & (t.valeur == val) & (t.config == c)].taux
            cells.append(f"{100 * v.iloc[0]:.1f} \\%" if len(v) else "--")
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    FIGURES.mkdir(exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RESULTS / "runs.csv")
    summ = summary(runs)
    summ.to_csv(RESULTS / "summary.csv", index=False)
    comp = comparisons(runs)
    comp.to_csv(RESULTS / "comparaisons_bootstrap.csv", index=False)
    pt = per_type_auroc()
    pt.to_csv(RESULTS / "auroc_par_type.csv", index=False)
    typ, flips = error_typology()
    typ.to_csv(RESULTS / "typologie_erreurs.csv", index=False)
    flips.to_csv(RESULTS / "images_recuperees_perdues.csv", index=False)

    fig_main(summ); fig_forest(comp); fig_dose(summ); fig_errors(typ); fig_examples()
    if (RESULTS / "generative_metrics.csv").exists():
        fig_distances()
        (GEN / "tab_generatif.tex").write_text(tex_gen(), encoding="utf-8")
    (GEN / "tab_principal_rares.tex").write_text(tex_main(summ), encoding="utf-8")
    (GEN / "tab_connus_tous.tex").write_text(tex_known_all(summ), encoding="utf-8")
    (GEN / "tab_comparaisons.tex").write_text(tex_comp(comp), encoding="utf-8")
    (GEN / "tab_ablations.tex").write_text(tex_ablations(summ), encoding="utf-8")
    (GEN / "tab_erreurs.tex").write_text(tex_errors(typ), encoding="utf-8")
    pt_tab = pt.groupby(["categorie", "type", "groupe", "config"]).auroc.mean().unstack("config")
    pt_tab.to_csv(RESULTS / "auroc_par_type_moyen.csv")
    print(comp[comp.subset == "rare"].round(4).to_string(index=False))
    print("\nFigures ->", FIGURES, "\nTableaux ->", GEN)


if __name__ == "__main__":
    main()
