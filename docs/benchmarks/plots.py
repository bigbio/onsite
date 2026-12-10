"""Draw the localization benchmark figures from the tables in data/.

Usage: python3 plots.py   (run from any directory; writes PNG at 200 dpi and SVG to img/)
Needs matplotlib >= 3.7. The figures are drawn only from the TSV files next to this script.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
IMG = HERE / "img"

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TIE = "#c9c9c9"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

CLASSES = [
    ("pY", "Phospho-Y, kit"),
    ("acK", "Acetyl-K, kit"),
    ("meK", "Methyl-K, kit"),
    ("ggK", "GG-K, kit"),
    ("cit-syn", "Citrullination, synthetic"),
    ("ggK-real", "GG-K, biological*"),
    ("me-real", "Methyl-K/R, biological*"),
    ("cit-real", "Citrullination, biological*"),
]
# Biological sets of the second batch, drawn in their own figure.
BIO_CLASSES = [
    ("succK-real", "Succinyl-K, biological*"),
    ("lacK-real", "Lactyl-K, biological*"),
    ("pSTY-real", "Phospho-S/T/Y, biological*"),
    ("acK-real", "Acetyl-K, biological*"),
    ("ggK-ath", "GG-K, plant, biological*"),
    ("cit-real2", "Citrullination, biological*"),
]
LABEL = dict(CLASSES + BIO_CLASSES)
FOOT_REAL = "* biological sets have no ground truth: agreement with the identification engines' site"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.fonttype": "none",
    }
)


def read(name):
    with open(DATA / name, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def save(fig, stem):
    IMG.mkdir(exist_ok=True)
    fig.savefig(IMG / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(IMG / f"{stem}.svg", bbox_inches="tight", metadata={"Creator": None, "Date": None})
    plt.close(fig)


def hgrid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def flr_calibration():
    """(c) LucXor-model FLR estimate against the observed error at global FLR <= 0.05."""
    pts = []
    for r in read("flr_calibration.tsv"):
        if r["build"] != "after" or r["threshold"] != "0.05" or not r["observed"]:
            continue
        algo = "A3" if r["score"] == "lucxor" else "A5"
        lo = float(r["observed_lo"]) if r["observed_lo"] else None
        hi = float(r["observed_hi"]) if r["observed_hi"] else None
        pts.append((r["class"], algo, float(r["estimated"]), float(r["observed"]), lo, hi, int(r["passing_psms"])))
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    floor = 1e-4
    ax.plot([floor, 0.2], [floor, 0.2], color=TEXT2, linewidth=1, linestyle="--")
    ax.text(0.09, 0.115, "estimate = observed", rotation=40, fontsize=7.5, color=TEXT2)
    for cls, algo, x, y, lo, hi, n in pts:
        real = cls.endswith("-real")
        colour = AQUA if algo == "A3" else (ORANGE if real else BLUE)
        yv = max(y, floor)
        if lo is not None:
            ax.plot([x, x], [max(lo, floor), max(hi, floor)], color=colour, linewidth=1.6)
        ax.plot(
            [x], [yv], marker="o", markersize=8, color=colour,
            markerfacecolor="white" if real else colour, markeredgewidth=1.6, linestyle="none",
        )
        name = LABEL[cls] + (" · lucxor" if algo == "A3" else "")
        ax.annotate(name, (x, yv), xytext=(7, -3), textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(floor, 0.2)
    ax.set_ylim(floor, 0.2)
    ticks = [1e-4, 1e-3, 1e-2, 1e-1]
    names = ["0.01 %", "0.1 %", "1 %", "10 %"]
    ax.set_xticks(ticks, names)
    ax.set_yticks(ticks, names)
    hgrid(ax, "both")
    ax.set_xlabel("estimated FLR: mean local FLR of PSMs passing global FLR ≤ 5 % (%)")
    ax.set_ylabel("observed error of the passing PSMs (%)")
    ax.set_title("Is the LucXor-model FLR honest? (localize --score lucxor)", loc="left", fontsize=11)
    fig.text(
        0.0, -0.06,
        "Filled: reference from synthetic peptides. Hollow: biological set, agreement with engines only.\n"
        "Bars: 95 % run-resampled bootstrap (200 resamples; kit classes have only 2-3 runs).\n"
        "Values below 0.01 % drawn at the axis floor. Biological citrullination: no PSM passes, not shown.",
        fontsize=7.5, color=TEXT2,
    )
    save(fig, "flr")


def cost():
    """(d) Wall time per 1,000 input PSMs with one and four threads, localize vs localize --score lucxor."""
    rows = {(r["class"], r["label"]): float(r["wall_s_per_1000"]) for r in read("cost.tsv")}
    fig, ax = plt.subplots(figsize=(8, 6.2))
    series = [
        ("A4_t1", "localize, 1 thread", BLUE, None),
        ("A4_t4", "localize, 4 threads", BLUE, "////"),
        ("A5_t1", "localize --score lucxor, 1 thread", ORANGE, None),
        ("A5_t4", "localize --score lucxor, 4 threads", ORANGE, "////"),
    ]
    h = 0.19
    for i, (lab, name, colour, hatch) in enumerate(series):
        ys, xs = [], []
        for j, (cls, _) in enumerate(CLASSES):
            v = rows.get((cls, lab))
            if v is None:
                continue
            ys.append(j + (i - 1.5) * h)
            xs.append(v)
        ax.barh(
            ys, xs, height=h * 0.92,
            color=colour if hatch is None else "white", edgecolor=colour,
            hatch=hatch, linewidth=1.0, label=name,
        )
        for yv, xv in zip(ys, xs):
            ax.text(xv * 1.06, yv, f"{xv:.2f}", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(CLASSES)), [n.replace("*", "") for _, n in CLASSES])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.03, 15)
    ax.set_xticks([0.05, 0.1, 0.5, 1, 5, 10], ["0.05", "0.1", "0.5", "1", "5", "10"])
    hgrid(ax, "x")
    ax.set_xlabel("wall time per 1,000 input PSMs (s, log scale; includes reading the mzML)")
    ax.set_title("Run time: localize vs localize --score lucxor", loc="left", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2, frameon=False, fontsize=8)
    save(fig, "cost")


SITE_ALGO = {
    "A1": "ascore, AScore >= 20",
    "A2": "phosphors, probability >= 0.99",
    "A3": "lucxor, local FLR < 0.01",
    "A4": "localize, gap >= 20 dB",
    "A5p": "localize --score lucxor, local FLR < 0.01",
}
CURVE_COLOUR = {"A1": "#8e6bd1", "A2": "#c94f9a", "A3": AQUA, "A4": BLUE, "A5p": ORANGE}


def site_bars(ax, rows, cls, name, engines="sites reported by the search engines"):
    """One panel: stacked bars of correct, false and not localized peptides for every method of a class."""
    rs = [r for r in rows if r["cls"] == cls]
    y = np.arange(len(rs))
    cor = np.array([int(r["correct"]) for r in rs])
    fal = np.array([int(r["false"]) for r in rs])
    nol = np.array([int(r["not_localized"]) for r in rs])
    ax.barh(y, cor, color=BLUE, height=0.7, label="correct site")
    ax.barh(y, fal, left=cor, color=ORANGE, height=0.7, label="false site")
    ax.barh(y, nol, left=cor + fal, color=TIE, height=0.7, label="not localized (ambiguous)")
    total = int(rs[0]["peptides"])
    for yi, c, f, r in zip(y, cor, fal, rs):
        pct = 100 * f / (c + f) if f else 0.0
        note = f"{c:,} correct" + (f", {f} false ({pct:.2g} %)" if f else ", 0 false")
        ax.text(total * 1.02, yi, note, va="center", fontsize=7, color=TEXT)
    ax.set_yticks(y, [SITE_ALGO[r["method"]] for r in rs], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, total * 1.75)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    se = int(rs[0]["se_sites"])
    ax.set_title(f"{name}: {total:,} peptides, {se:,} {engines}", loc="left", fontsize=8.5)
    ax.set_xticks([0, total], ["0", f"{total:,}"], fontsize=7)


def sites():
    """Peptide sites per class: localized correctly, localized wrongly, not localized."""
    rows = read("sites.tsv")
    fig, axes = plt.subplots(4, 2, figsize=(10, 9.6))
    for ax, (cls, name) in zip(axes.flat, CLASSES):
        site_bars(ax, rows, cls, name)
    axes.flat[0].legend(loc="upper left", bbox_to_anchor=(0, 1.55), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Sites per peptide: the site of the best-scoring PSM of each peptide", x=0.01, ha="left", fontsize=11, y=1.03)
    fig.text(
        0.01, -0.03,
        "A peptide is not localized when its best-scoring PSM is below the cutoff, is a tie, or its best PSMs disagree. "
        "The search engines report more sites\nthan peptides when different PSMs of one peptide carry the modification on "
        "different residues. " + FOOT_REAL + ".",
        fontsize=7.5, color=TEXT2,
    )
    fig.tight_layout()
    save(fig, "sites")


def sites_biological():
    """Peptide sites per biological set of the second batch (one panel per class present in sites.tsv)."""
    rows = read("sites.tsv")
    present = {r["cls"] for r in rows}
    classes = [c for c in BIO_CLASSES if c[0] in present]
    n = len(classes)
    nrow = (n + 1) // 2
    height = [max(sum(r["cls"] == c[0] for r in rows) for c in classes[2 * i:2 * i + 2]) for i in range(nrow)]
    fig, axes = plt.subplots(
        nrow, 2, figsize=(12.5, 0.55 * sum(height) + 0.9 * nrow + 1.2), squeeze=False,
        gridspec_kw={"height_ratios": height},
    )
    for i, (ax, (cls, name)) in enumerate(zip(axes.flat, classes)):
        site_bars(ax, rows, cls, name, engines="engine sites")
        ax.set_ylim(height[i // 2] - 0.5, -0.5)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle("Biological sets: sites per peptide, the site of the best-scoring PSM of each peptide",
                 x=0.01, ha="left", fontsize=11, y=0.995)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.955), ncol=3, frameon=False, fontsize=8)
    fig.text(
        0.01, 0.0,
        "A peptide is not localized when its best-scoring PSM is below the cutoff, is a tie, or its best PSMs disagree. "
        "Engine sites: sites reported by the search engines.\n" + FOOT_REAL + ". A false site is a disagreement, not a proven error.",
        fontsize=7.5, color=TEXT2, va="top",
    )
    fig.tight_layout(rect=(0, 0.0, 1, 0.92))
    save(fig, "sitesbio")


def sitecurve():
    """Correct sites against the share of false sites over all cutoffs (synthetic sets only)."""
    rows = read("sitecurve.tsv")
    usual = {(r["cls"], r["method"]): r for r in read("sites.tsv")}
    syn = [c for c in CLASSES if c[0] in ("pY", "cit-syn")]
    fig, axes = plt.subplots(1, len(syn), figsize=(10, 4.2), sharey=False)
    for ax, (cls, name) in zip(axes, syn):
        methods = sorted({r["method"] for r in rows if r["cls"] == cls})
        for m in methods:
            pts = [(float(r["false_pct"]), int(r["correct"])) for r in rows
                   if r["cls"] == cls and r["method"] == m and r["false_pct"] not in ("", "nan")]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=CURVE_COLOUR[m], linewidth=1.4,
                    label=SITE_ALGO[m].split(",")[0])
            u = usual.get((cls, m))
            if u:
                ax.plot([float(u["false_pct"])], [int(u["correct"])], marker="o", color=CURVE_COLOUR[m], markersize=5)
        ax.set_xlim(-0.1, 3)
        ax.set_title(name, loc="left", fontsize=9)
        ax.set_xlabel("false sites (%)")
        hgrid(ax, "y")
    axes[0].set_ylabel("correct sites")
    axes[0].legend(loc="lower right", frameon=False, fontsize=7)
    fig.suptitle("Correct sites against false sites over all cutoffs (dot: usual cutoff)",
                 x=0.01, ha="left", fontsize=11, y=1.04)
    fig.text(0.01, -0.06, "Synthetic sets with errors to show; on the acetyl-, methyl- and GG-K pools every method has at most "
             "one false site at any cutoff (data/sitecurve.tsv).", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    save(fig, "sitecurve")


def main():
    sites()
    sites_biological()
    sitecurve()
    flr_calibration()
    cost()


if __name__ == "__main__":
    main()
