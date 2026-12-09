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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
IMG = HERE / "img"

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TIE = "#c9c9c9"
NOSCORE = "#ffffff"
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
LABEL = dict(CLASSES)
ALGO = {
    "A1": "ascore",
    "A2": "phosphors",
    "A3": "lucxor",
    "A4": "localize",
    "A5": "localize --score lucxor",
}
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


def outcomes():
    """(a) Share of correct, wrong, tied and unscored top sites per class and algorithm."""
    counts = {r["class"]: r for r in read("counts.tsv")}
    rows = []
    for r in read("coverage_top1.tsv"):
        if r["class"] != "pY" and r["algo"] not in ("A4", "A5"):
            continue
        base = int(counts[r["class"]]["hard_with_truth"])
        c, w, t = int(r["correct"]), int(r["wrong"]), int(r["ties"])
        rows.append((r["class"], r["algo"], c / base, w / base, t / base, (base - c - w - t) / base, base))
    order = {k: i for i, (k, _) in enumerate(CLASSES)}
    rows.sort(key=lambda x: (order[x[0]], x[1]))

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    y = []
    labels = []
    pos = 0.0
    last = None
    for cls, algo, *_ in rows:
        if last is not None and cls != last:
            pos += 0.6
        y.append(pos)
        labels.append(f"{LABEL[cls]}  ·  {ALGO[algo]}")
        pos += 1.0
        last = cls
    segs = [("correct", BLUE, 2), ("wrong", ORANGE, 3), ("tie", TIE, 4), ("not scored", NOSCORE, 5)]
    left = [0.0] * len(rows)
    for name, colour, idx in segs:
        vals = [r[idx] for r in rows]
        ax.barh(
            y,
            vals,
            left=left,
            height=0.78,
            color=colour,
            edgecolor="white" if name != "not scored" else TEXT2,
            linewidth=0.8 if name != "not scored" else 0.5,
            hatch="////" if name == "not scored" else None,
            label=name,
        )
        left = [a + b for a, b in zip(left, vals)]
    for yi, r in zip(y, rows):
        note = f"wrong {r[3] * 100:.2f} %   tie {r[4] * 100:.1f} %"
        if r[5] > 0.0005:
            note += f"   not scored {r[5] * 100:.1f} %"
        ax.text(1.01, yi, note, va="center", fontsize=7.5, color=TEXT)
        ax.text(0.01, yi, f"{r[2] * 100:.1f} %", va="center", fontsize=7.5, color="white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("share of hard PSMs with a reference site (%)")
    ax.set_title("Top-site outcome per class and algorithm (hard PSMs)", loc="left", fontsize=11)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.07), frameon=False, fontsize=8)
    fig.text(0.0, 0.0, FOOT_REAL, fontsize=7.5, color=TEXT2)
    save(fig, "outcomes")


def tier_panels(algo, score, bins, stem, title, xlabel):
    """(b) Accuracy of the top site by the algorithm's own score bin, one panel per class."""
    data = {}
    for r in read("tiers.tsv"):
        if r["algo"] == algo and r["score"] == score:
            data.setdefault(r["class"], {})[r["bin"]] = (int(r["n"]), float(r["acc"]) if r["acc"] else None)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharey=True)
    for ax, (cls, name) in zip(axes.flat, CLASSES):
        d = data.get(cls, {})
        xs = list(range(len(bins)))
        acc = [d.get(b, (0, None))[1] if d.get(b, (0, None))[0] > 0 else None for b in bins]
        ns = [d.get(b, (0, None))[0] for b in bins]
        heights = [a if a is not None else 0 for a in acc]
        ax.bar(xs, heights, width=0.72, color=BLUE, edgecolor="white")
        for x, a, n in zip(xs, acc, ns):
            if n == 0:
                ax.text(x, 0.03, "n=0", ha="center", fontsize=6.5, color=TEXT2)
            else:
                ax.text(x, min(a, 1.0) + 0.02, f"{a * 100:.0f}", ha="center", fontsize=6.5, color=TEXT)
                ax.text(x, -0.17, f"{n:,}", ha="center", fontsize=6, color=TEXT2, transform=ax.get_xaxis_transform())
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xticks(xs, bins, fontsize=7)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
        hgrid(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("top site correct (%)")
    fig.supxlabel(xlabel + "   (grey numbers under the axis: PSMs per bin)", fontsize=9, y=0.0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.text(0.01, -0.04, FOOT_REAL + "; ties count as not correct", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    save(fig, stem)


def flr_calibration():
    """(c) LucXor-model FLR estimate against the observed error at global FLR <= 0.05."""
    boot = {(r["class"], r["metric"]): r for r in read("bootstrap.tsv")}
    pts = []
    for r in read("flr_honesty.tsv"):
        if r["algo"] not in ("A3", "A5") or r["threshold"] != "0.05" or not r["observed_error"]:
            continue
        b = boot.get((r["class"], f"{r['algo']}_obs_err_at_gflr05"))
        lo = float(b["low"]) if b and b["low"] else None
        hi = float(b["high"]) if b and b["high"] else None
        pts.append((r["class"], r["algo"], float(r["estimated_flr"]), float(r["observed_error"]), lo, hi, int(r["n_pass"])))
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


def agreement():
    """(e) Pairwise top-site agreement on phospho-Y (hard PSMs scored by both, no tie)."""
    names = ["A1", "A2", "A3", "A4", "A5"]
    m = {}
    for r in read("agreement.tsv"):
        if r["class"] == "pY":
            m[(r["a"], r["b"])] = (float(r["agree"]), int(r["n"]))
    fig, ax = plt.subplots(figsize=(6.2, 5.2))

    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])
    grid = [[None] * 5 for _ in range(5)]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            v = m.get((a, b)) or m.get((b, a))
            if i > j and v:
                grid[i][j] = v
    rows_, cols_ = names[1:], names[:-1]
    arr = np.full((4, 4), np.nan)
    for i, a in enumerate(rows_):
        for j, b in enumerate(cols_):
            v = grid[i + 1][j]
            if v:
                arr[i, j] = v[0] * 100
                colour = "white" if v[0] * 100 > 98.2 else TEXT
                ax.text(j, i, f"{v[0] * 100:.1f} %\nn={v[1]:,}", ha="center", va="center", fontsize=7.5, color=colour)
    im = ax.imshow(arr, cmap=cmap, vmin=95, vmax=100)
    ax.set_xticks(range(4), [ALGO[a] for a in cols_], rotation=30, ha="right")
    ax.set_yticks(range(4), [ALGO[a] for a in rows_])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("same top site (%)")
    ax.set_title("Phospho-Y: pairwise top-site agreement", loc="left", fontsize=11)
    fig.text(0.0, -0.1, "Hard PSMs scored by both algorithms with no tie in either.", fontsize=7.5, color=TEXT2)
    save(fig, "agreement")


def main():
    outcomes()
    tier_panels(
        "A4", "dB gap", ["<10", "10-20", "20-40", "40-80", "80-200", ">200"], "tiers_localize",
        "localize: accuracy by score gap of the top site (onsite_site_delta)", "score gap of the top site (dB)",
    )
    tier_panels(
        "A5", "local FLR", ["[0,.01)", "[.01,.05)", "[.05,.10)", "[.10,.25)", "[.25,1]"], "tiers_lucxor",
        "localize --score lucxor: accuracy by local FLR of the PSM (onsite_lucxor_local_flr)", "local FLR bin",
    )
    flr_calibration()
    cost()
    agreement()


if __name__ == "__main__":
    main()
