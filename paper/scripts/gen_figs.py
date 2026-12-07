#!/usr/bin/env python3
"""Figures of the paper, built only from recorded results. One function per figure; each writes
paper/figures/<name>.pdf (vector, fonts embedded) and a 300-dpi PNG for checking.

  python paper/scripts/gen_figs.py [reading] [screen]      Fig. 1 = fig_reading, Fig. 2 = fig_screen

Style: LNCS text block is 122 mm wide; Computer Modern (cmr10 + cm mathtext) to match the llncs body font; 7-8 pt text.
Colour: Okabe-Ito slots (CVD-safe), used as emphasis (one hue for the point of the figure, greys for context).
Sources: paper/results/t2_screen.json (t2_screen.py), review_numbers.json (review_numbers.py), r6_checks.json
(r6_checks.py), $PRED_DIR/screen/*.jsonl (screen reads and views), $PRED_DIR/full/*.jsonl (full-data reads)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import PAPER, O as FULL, F as FT, S3 as SCR, RESULTS  # noqa: E402
FIGDIR = PAPER / "figures"; FIGDIR.mkdir(parents=True, exist_ok=True)
TEXTW = 122 / 25.4                     # LNCS text width in inches
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
BLUE, VERM, ORANGE, GREEN, SKY = "#0072B2", "#D55E00", "#E69F00", "#009E73", "#56B4E9"
GREY, LIGHTBLUE = "#a6a6a6", "#dbe9f5"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    fig.savefig(FIGDIR / f"{name}.pdf"); fig.savefig(FIGDIR / f"{name}.png", dpi=300); plt.close(fig)
    print("wrote", FIGDIR / f"{name}.pdf")


def hgrid(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)


# ------------------------------------------------------------------ Fig. 2: every screen configuration against digits + CE
# Definitions (configs/screen/*.yaml):
# sOrd = sB + ordinal init (CE); sNTLs3 = sB + NTL; the other loss/head rows = sSoft2 + one change; sSoft2T = sSoft2 +
# coord_text_mask (text positions cannot emit ruler tokens) + coordinate grammar at decoding; sRD2 = sSoft2's target, the
# written value fed back as digits; sR12MTP = sDual2 + 3 train-only heads; sSoft2ep2 = sSoft2 with 2 epochs.
SCREEN_LEFT = [
    ("Format and target", "sA", "digits, CE"),
    ("Format and target", "sAsoft2", r"digits, $\sigma{=}2$"),
    ("Format and target", "sB@median", "ruler, CE"),
    ("Format and target", "sSoft2@median", r"ruler, $\sigma{=}2$"),
    ("Format and target", "sSoft2ep2@median", r"ruler, $\sigma{=}2$, 2 epochs"),
    ("Ruler + digit copy", "sDual2@median", "run 1"),
    ("Ruler + digit copy", "sDualDup@median", "run 2, one pass over a doubled file"),
    ("Ruler + digit copy", "sDualAnn@median", r"annotator-scaled $\sigma$"),
    ("Ruler + digit copy", "sDualS2@median", r"$\sigma{=}2$ on the digit copy too"),
    ("Ruler + digit copy", "sR12MTP@median", "heads for later coordinates (training only)"),
    ("Digit copy replaced by", "sAug2@median", "crops"),
    ("Digit copy replaced by", "sPL2@median", "pseudo-labelled VQA images"),
    ("Digit copy replaced by", "sAnsX2@median", "records with other crowd answers"),
]
SCREEN_RIGHT = [
    ("Ruler, CE, plus", "sNTLs3@median", "number token loss"),
    ("Ruler, CE, plus", "sOrd@median", "rows initialised in value order"),
    (r"Ruler, $\sigma{=}2$, plus", "sSoft2N3@median", "number token loss"),
    (r"Ruler, $\sigma{=}2$, plus", "sFour2@median", "Fourier input features"),
    (r"Ruler, $\sigma{=}2$, plus", "sFourOut2@median", "Fourier output head"),
    (r"Ruler, $\sigma{=}2$, plus", "sNest2@median", "coarse and fine value heads"),
    (r"Ruler, $\sigma{=}2$, plus", "sR11RPS@median", "ranked probability score"),
    (r"Ruler, $\sigma{=}2$, plus", "sSoft2E@median", "expected-IoU term"),
    (r"Ruler, $\sigma{=}2$, plus", "sSoft2T@median", "no ruler tokens in text"),
    (r"Ruler, $\sigma{=}2$, plus", "sRD2@median", "value fed back as digits"),
    (r"Ruler, $\sigma{=}2$, plus", "sRD2E@median", "the same, plus expected IoU"),
]


def _forest(ax, ROWS, getd, half, ref_key=None):
    ys, y, last, heads = [], 0.0, None, []
    for g, k, lab in ROWS:
        if g != last:
            if last is not None:
                y += 0.35
            heads.append((y, g)); y += 1.0; last = g
        ys.append(y); y += 1.0
    ax.axvspan(-half, half, color=LIGHTBLUE, lw=0, zorder=0.5)   # gap between two runs of one recipe (not an interval)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1); hgrid(ax)
    for (g, k, lab), yy in zip(ROWS, ys):
        if k == ref_key:
            ax.plot([0], [yy], marker="o", ms=3.2, mfc="white", mec=INK, mew=0.8, zorder=3)
            continue
        d, lo, hi = getd(k); c = BLUE if k in ("sDual2@median", "sDualDup@median") else INK
        ax.errorbar([d], [yy], xerr=[[d - lo], [hi - d]], fmt="o", ms=3.0, color=c, mfc=c, mec="white", mew=0.4,
                    elinewidth=0.8, capsize=0, zorder=3)
    ax.set_yticks(ys, [lab for _, _, lab in ROWS]); ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(y - 0.5, -0.75); ax.set_xlim(-3.0, 2.0); ax.set_xticks([-3, -2, -1, 0, 1, 2])
    ax.spines["left"].set_visible(False)
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer()
    x0 = min(t.get_window_extent(rend).x0 for t in ax.get_yticklabels())
    xa = ax.transAxes.inverted().transform((x0, 0))[0]
    for yy, g in heads:
        ax.text(xa, yy, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.0, color=INK2)
    return y


def fig_screen():
    """Left: every screen configuration minus digits + CE (t2_screen.json). Right: each extension minus
    the configuration it extends (review_numbers.py d_vs_base, 2,000 image resamples). Band: +-(gap between the two runs
    of the digit-view recipe), drawn in both panels and captioned as not an interval."""
    T = json.loads((RESULTS / "t2_screen.json").read_text())["rows"]
    V = json.loads((RESULTS / "review_numbers.json").read_text())["d_vs_base"]
    miss = [k for _, k, _ in SCREEN_LEFT if k not in T] + [k for _, k, _ in SCREEN_RIGHT if k not in V]
    assert not miss, f"missing {miss}: rerun scripts/t2_screen.py and scripts/review_numbers.py"
    half = json.loads((RESULTS / "r6_checks.json").read_text())["noise"]["threshold95"]  # t(5) x registered SD of a two-run difference
    with plt.rc_context({"ytick.labelsize": 7.0, "xtick.labelsize": 7.0}):
        fig = plt.figure(figsize=(TEXTW, 1.72))
        L = fig.add_axes([0.255, 0.15, 0.235, 0.83]); R = fig.add_axes([0.755, 0.15, 0.235, 0.83 * 13.15 / 15.35])
        _forest(L, SCREEN_LEFT, lambda k: T[k]["d_vs_sA"], half, ref_key="sA")
        _forest(R, SCREEN_RIGHT, lambda k: (V[k]["diff"], V[k]["lo"], V[k]["hi"]), half)
        L.set_xlabel("minus digits with CE (points)", fontsize=7.0, labelpad=2)
        R.set_xlabel("minus the configuration extended (points)", fontsize=7.0, labelpad=2)
        save(fig, "fig_screen")


# ------------------------------------------------------------------ helpers for per-image paired differences
def rows(path):
    return {json.loads(l)["image_id"]: json.loads(l) for l in open(path)}


def paired(a, b, seed=0, B=2000):
    """a, b: dicts image_id -> row with 'iou'; returns mean(b - a) and 95% bootstrap interval, in points."""
    ids = sorted(set(a) & set(b)); d = np.array([float(b[i]["iou"]) - float(a[i]["iou"]) for i in ids])
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), len(ids)


def screen_pair(arm_a, arm_b, splits=("dev", "dev2")):
    A, Bv = {}, {}
    for sp in splits:
        A.update(rows(SCR / f"{arm_a}_{sp}.jsonl")); Bv.update(rows(SCR / f"{arm_b}_{sp}.jsonl"))
    return paired(A, Bv)


# ------------------------------------------------------------------ Fig. 1: reading the ruler (within one set of weights)
def fig_reading():
    fs = 7.0
    with plt.rc_context({"xtick.labelsize": fs, "ytick.labelsize": fs, "axes.labelsize": 7.2, "legend.fontsize": 6.8}):
        fig = plt.figure(figsize=(TEXTW, 1.68))
        A = fig.add_axes([0.068, 0.27, 0.245, 0.6]); Bx = fig.add_axes([0.395, 0.27, 0.185, 0.6]); C = fig.add_axes([0.665, 0.27, 0.33, 0.6])
        # (a) one AGREED screen image: recorded distributions of y2 for the four views, as CDFs, and their
        #     mixture (view files). Search: agreed images whose mixture box is right against both annotators while the one-view
        #     box is wrong against both (8 found); this one has the same answer in all four views and a split y2 (original
        #     view: mass 0.29 near the reference, 0.47 near 870). Box IoU 0.19 -> 0.83 official, 0.14 -> 0.67 other.
        iid, sp, slot = "VizWiz_train_00010861.jpg", "dev", 3
        grid = np.arange(0, 1001); cdfs = []
        for v in ["", "~scale1.15", "~scale0.85", "~bright1.15"]:
            r = rows(SCR / f"sDual2@median{v}_{sp}.jsonl")[iid]; pr = np.zeros(1001)
            for bb, q in r["dist"][slot]["top"]:
                pr[int(bb)] += float(q)
            cdf = np.cumsum(pr / pr.sum()); cdfs.append(cdf)
            A.step(grid, cdf, where="post", color=INK if not v else GREY, lw=0.9 if not v else 0.6, zorder=2 if not v else 1.5,
                   label="original" if not v else ("other views" if v == "~scale1.15" else None))
        mix = np.mean(cdfs, axis=0); med = int(np.searchsorted(mix, 0.5))
        A.step(grid, mix, where="post", color=BLUE, lw=1.3, zorder=3, label="mixture")
        r0 = rows(SCR / f"sDual2@median_{sp}.jsonl")[iid]
        gt = r0["gt"][slot] / float(r0["W"] if slot % 2 == 0 else r0["H"]) * 1000
        own = int(np.searchsorted(cdfs[0], 0.5))           # median of the plotted (recorded) original distribution
        A.axhline(0.5, color=GRID, lw=0.6, zorder=1); A.axvline(gt, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
        A.plot([own], [0.5], "o", ms=3.0, mfc="white", mec=INK, mew=0.8, zorder=4)
        A.plot([med], [0.5], "o", ms=3.2, color=BLUE, mec="white", mew=0.4, zorder=4)
        A.text(own - 10, 0.585, f"{own}", fontsize=fs, color=INK, va="center", ha="right")
        A.text(med + 10, 0.42, f"{med}", fontsize=fs, color=BLUE, va="center", ha="left")
        lo = 100 * int(min(gt, med, own) // 100) - 20; hi = 100 * int(max(gt, med, own) // 100 + 1) + 20
        A.set_xlim(lo, hi); A.set_ylim(0, 1.02); A.set_yticks([0, 0.5, 1.0]); A.set_xticks(list(range(lo + 20, hi, 100)))
        A.set_xlabel(f"value of ${'xy'[slot % 2]}_{1 + slot // 2}$ (ticks)"); A.set_ylabel("cumulative probability")
        A.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=5.8, handlelength=0.9, borderaxespad=0.15, frameon=False, labelspacing=0.05, handletextpad=0.4)
        A.set_title("(a) One coordinate, four views", loc="left", fontsize=7.2, pad=3)
        # (b) median minus mode by training target (screen dev: the only split with both reads) + full-data CE on test
        items = [("CE", "sB"), ("1", "sSoft1"), ("2", "sSoft2"), ("3", "sSoft3"), ("5", "sSoft5")]
        for j, (lab, arm) in enumerate(items):
            d, lo, hi, n = paired(rows(SCR / f"{arm}_dev.jsonl"), rows(SCR / f"{arm}@median_dev.jsonl"))
            Bx.errorbar([j], [d], yerr=[[d - lo], [hi - d]], fmt="o", ms=3.0, color=INK, mec="white", mew=0.4, elinewidth=0.8, capsize=0, zorder=3)
        d, lo, hi, n = paired(rows(FULL / "B_test.jsonl"), rows(FULL / "B_test@median.jsonl")); jt = len(items) + 0.7
        Bx.errorbar([jt], [d], yerr=[[d - lo], [hi - d]], fmt="o", ms=3.2, color=BLUE, mec="white", mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
        Bx.axhline(0, color=INK2, lw=0.6, zorder=1); hgrid(Bx, "y"); Bx.axvline(len(items) - 0.15, color=GRID, lw=0.6)
        Bx.set_xticks(list(range(len(items))) + [jt], [lab for lab, _ in items] + ["CE"])
        Bx.text(2, 1.75, "screen dev", ha="center", va="center", fontsize=6.3, color=INK2)
        Bx.text(jt, 1.75, "test", ha="center", va="center", fontsize=6.3, color=INK2)
        Bx.set_xlabel(r"target (CE or $\sigma$)"); Bx.set_ylim(-1.6, 2.0); Bx.set_ylabel("median $-$ mode (points)")
        Bx.set_title("(b) Median read", loc="left", fontsize=7.2, pad=3)
        # (c) test-time views of one model, each minus the one-view read: sDual2 on the screen (dev + dev2 = 3,000);
        #     full-data test rows (Dual) appended once they exist
        def pool(arm, d=SCR, splits=("dev", "dev2")):
            out = {}
            for spl in splits:
                out.update(rows(d / f"{arm}_{spl}.jsonl"))
            return out
        base = pool("sDual2@median")
        R = [("scale\n1.15", pool("sDual2@median~scale1.15"), GREY), ("scale\n0.85", pool("sDual2@median~scale0.85"), GREY),
             ("bright\n1.15", pool("sDual2@median~bright1.15"), GREY), ("box\nmedian", pool("sDual2@tta4med"), INK),
             ("mixture", pool("sDual2@tta4mix"), BLUE)]
        xs, labs = [], []
        for j, (lab, Dd, c) in enumerate(R):
            d, lo, hi, n = paired(base, Dd)
            C.errorbar([j], [d], yerr=[[d - lo], [hi - d]], fmt="o", ms=3.0, color=c, mec="white", mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
            xs.append(j); labs.append(lab)
        C.text(2, 1.75, "screen, $n$=3,000", ha="center", va="center", fontsize=6.3, color=INK2)
        if (FT / "Dual@tta4mix_test.jsonl").exists():
            bt = rows(FT / "Dual@median_test.jsonl"); x0 = len(R) + 0.7
            for j, (lab, f, c) in enumerate((("box\nmedian", "Dual@tta4med_test.jsonl", INK), ("mixture", "Dual@tta4mix_test.jsonl", BLUE))):
                d, lo, hi, n = paired(bt, rows(FT / f))
                C.errorbar([x0 + j], [d], yerr=[[d - lo], [hi - d]], fmt="o", ms=3.0, color=c, mec="white", mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
                xs.append(x0 + j); labs.append(lab)
            C.axvline(len(R) - 0.15, color=GRID, lw=0.6); C.text(x0 + 0.5, 1.75, "test", ha="center", va="center", fontsize=6.3, color=INK2)
        C.axhline(0, color=INK2, lw=0.6, zorder=1); hgrid(C, "y")
        C.set_xticks(xs, labs); C.set_ylim(-1.3, 2.0); C.set_ylabel("minus original view (points)")
        C.set_title("(c) Test-time views", loc="left", fontsize=7.2, pad=3)
        save(fig, "fig_reading")


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"screen", "reading"}
    for name, f in (("screen", fig_screen), ("reading", fig_reading)):
        if name in want:
            f()
