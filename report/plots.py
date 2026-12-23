"""Figures and tables for the report: speed dot plot, one 4-panel embedding figure
per data set, and a LaTeX table of times and 10-NN accuracy (report/results/table.tex)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datasets import INFO, label_names, load  # noqa: E402
from run import DATASETS, METHODS  # noqa: E402

RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
EXT = sys.argv[1] if len(sys.argv) > 1 else "png"  # "png" (200 dpi) or "pdf" (vector, large)
NAMES = {"umappy": "umappy", "umap-learn": "umap-learn (default)", "umap-learn-modern": "umap-learn (modern)",
         "opentsne": "openTSNE"}
# Validated categorical palette (light surface); classes beyond 7 fold into a neutral "other".
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
METHOD_COLOR = {"umappy": PALETTE[0], "umap-learn": PALETTE[1], "umap-learn-modern": PALETTE[6],
                "opentsne": PALETTE[2]}
OTHER = "#c8c8c8"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "savefig.dpi": 200, "pdf.fonttype": 42})


_ACC = {}


def knn_acc(Y, y, key=None):
    if key is None or key not in _ACC:
        v = cross_val_score(KNeighborsClassifier(10), Y, y, cv=5, n_jobs=-1).mean()
        if key is None:
            return v
        _ACC[key] = v
    return _ACC[key]


def align(Y, ref):
    """Rotate/reflect Y onto ref (orthogonal Procrustes) so the panels are comparable."""
    A, B = Y - Y.mean(0), ref - ref.mean(0)
    U, _, Vt = np.linalg.svd(A.T @ B)
    return A @ (U @ Vt)


def fmt(t):
    if t is None or isinstance(t, str):
        return "> 10 min" if t == "timeout" else "failed"
    return f"{t:.2f} s" if t < 10 else f"{t:.0f} s" if t < 600 else f"{t / 60:.0f} min"


def embedding_figure(name, times, y):
    names = label_names(name)
    counts = np.bincount(y, minlength=len(names))
    top = list(np.argsort(-counts)[:7]) if len(names) > 7 else list(range(len(names)))
    color = {c: PALETTE[i] for i, c in enumerate(top)}
    other = [c for c in range(len(names)) if c not in color]
    n = len(y)
    size = float(np.clip(3e4 / n, 0.15, 6))
    order = np.random.RandomState(0).permutation(n)  # no class painted systematically on top
    cols = np.array([color.get(c, OTHER) for c in range(len(names))])[y]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    ref = None
    for ax, m in zip(axes.ravel(), METHODS):
        path = os.path.join(RES, f"{name}_{m}.npy")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        title = f"{NAMES[m]} · {fmt(times.get(f'{name}/{m}'))}"
        if not os.path.exists(path) or not isinstance(times.get(f"{name}/{m}"), float):
            ax.set_title(title, loc="left", fontsize=11)
            ax.text(0.5, 0.5, "not run (> 10 min)", ha="center", va="center", color=INK2,
                    transform=ax.transAxes)
            continue
        Y = np.load(path).astype(np.float64)
        Y = Y - Y.mean(0) if ref is None else align(Y, ref)
        ref = Y if ref is None else ref
        ax.scatter(Y[order, 0], Y[order, 1], s=size, c=cols[order], linewidths=0,
                   rasterized=False)
        for c in top:  # direct labels: class identity is not carried by colour alone
            med = np.median(Y[y == c], axis=0)
            ax.text(*med, names[c], fontsize=7.5, ha="center", va="center", color=INK,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
        ax.set_title(f"{title} · 10-NN acc {knn_acc(Y, y, (name, m)):.3f}", loc="left", fontsize=11)
        ax.set_aspect("equal", "datalim")
    handles = [plt.Line2D([], [], marker="o", ls="", color=color[c], markersize=7,
                          label=f"{names[c]} ({counts[c]:,})") for c in top]
    if other:
        handles.append(plt.Line2D([], [], marker="o", ls="", color=OTHER, markersize=7,
                                  label=f"{len(other)} other classes ({counts[other].sum():,})"))
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False,
               fontsize=8.5)
    fig.tight_layout(rect=(0, 0.055 if len(handles) > 4 else 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, f"{name}.{EXT}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def speed_figure(times, shapes):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ys = np.arange(len(DATASETS))[::-1]
    for i, m in enumerate(METHODS):
        t = [times.get(f"{d}/{m}") for d in DATASETS]
        x = [v if isinstance(v, float) else np.nan for v in t]
        # umappy and modern umap-learn often coincide: shift them apart vertically
        dodge = {"umappy": 0.13, "umap-learn-modern": -0.13}.get(m, 0)
        ax.plot(x, ys + dodge, "o", markersize=8, color=METHOD_COLOR[m], label=NAMES[m],
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for yy, d in zip(ys, DATASETS):
        v = [times.get(f"{d}/{m}") for m in METHODS]
        v = [t for t in v if isinstance(t, float)]
        ax.hlines(yy, min(v), max(v), color=GRID, lw=2, zorder=1)
    ax.set_yticks(ys, [f"{INFO[d][0]}  ({shapes[d][0]:,} × {shapes[d][1]})" for d in DATASETS])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("wall-clock time of fit, seconds (log scale)")
    ax.grid(axis="x", color=GRID, lw=0.8, which="major")
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.12), columnspacing=1.2, ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"speed.{EXT}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    times = json.load(open(os.path.join(RES, "times.json")))
    shapes, rows = {}, []
    for d in DATASETS:
        X, y = load(d)
        shapes[d] = X.shape
        embedding_figure(d, times, np.asarray(y))
        acc = {}
        for m in METHODS:
            p = os.path.join(RES, f"{d}_{m}.npy")
            acc[m] = knn_acc(np.load(p), y, (d, m)) if os.path.exists(p) else None
        t = {m: times.get(f"{d}/{m}") for m in METHODS}
        su = t["umap-learn"] / t["umappy"] if isinstance(t["umap-learn"], float) else None
        sm = t["umap-learn-modern"] / t["umappy"] if isinstance(t["umap-learn-modern"], float) else None
        st = t["opentsne"] / t["umappy"] if isinstance(t["opentsne"], float) else None
        acc = {m: (round(v, 3) if v is not None else None) for m, v in acc.items()}
        best = max(v for v in acc.values() if v is not None)
        a = " & ".join(("\\textbf{%.3f}" if v == best else "%.3f") % v if v is not None else "--"
                       for v in acc.values())
        rows.append(f"{INFO[d][0]} & {format(X.shape[0], ",").replace(",", "{,}")} & {X.shape[1]} & " +
                    " & ".join(fmt(t[m]).replace(" s", "\\,s") for m in METHODS) +
                    f" & {su:.1f}$\\times$ & {sm:.2f}$\\times$ & {st:.0f}$\\times$ & {a} \\\\")
        print(rows[-1], flush=True)
    speed_figure(times, shapes)
    if EXT == "png":
        readme_figure()
    open(os.path.join(RES, "table.tex"), "w").write("\n".join(rows) + "\n")


def readme_figure(width=1600):
    """A small copy of the MNIST figure for README.md (about a tenth of the png)."""
    from PIL import Image
    im = Image.open(os.path.join(FIG, "mnist.png")).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(os.path.join(HERE, "..", "docs", "mnist.webp"), quality=60, method=6)


if __name__ == "__main__":
    main()
