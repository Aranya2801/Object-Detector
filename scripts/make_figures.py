"""Turn results/benchmark.csv into the plots and tables used in the README.

    python scripts/make_figures.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RES = Path("results")
FIG = RES / "figures"
COLORS = {"yolov8n": "#257de0", "yolo11n": "#f47230", "yolo11s": "#00b894"}
MARKERS = {"yolov8n": "o", "yolo11n": "s", "yolo11s": "^"}
NICE = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur", "jpeg": "JPEG",
        "low_light": "Low light", "haze": "Haze"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})


def load():
    rows = list(csv.DictReader(open(RES / "benchmark.csv")))
    d = {}
    for r in rows:
        d[(r["model"], r["corruption"], int(r["severity"]), r["mode"])] = r
    return rows, d


def fig_degradation(d, models, corrs, sevs):
    fig, axes = plt.subplots(1, len(corrs), figsize=(3.0 * len(corrs), 3.0), sharey=True)
    for ax, c in zip(axes, corrs):
        for m in models:
            ys = [float(d[(m, "clean", 0, "raw")]["mAP50_95"])]
            ys += [float(d[(m, c, s, "raw")]["mAP50_95"]) for s in sevs]
            ax.plot([0] + sevs, ys, color=COLORS[m], marker=MARKERS[m], lw=2, ms=6, label=m)
        ax.set_title(NICE[c])
        ax.set_xticks([0] + sevs)
        ax.set_xlabel("severity (0 = clean)")
    axes[0].set_ylabel("mAP@[.5:.95], VOC07 test (500 imgs)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "degradation.png", dpi=150)
    plt.close(fig)


def fig_restoration(d, corrs, sevs, model="yolo11n"):
    labels, gains = [], []
    labels.append("clean")
    gains.append(float(d[(model, "clean", 0, "restored")]["mAP50_95"]) - float(d[(model, "clean", 0, "raw")]["mAP50_95"]))
    for c in corrs:
        for s in sevs:
            labels.append(f"{NICE[c]} {s}")
            gains.append(float(d[(model, c, s, "restored")]["mAP50_95"]) - float(d[(model, c, s, "raw")]["mAP50_95"]))
    gains = np.array(gains) * 100
    fig, ax = plt.subplots(figsize=(9, 3.4))
    cols = ["#257de0" if g >= 0 else "#f47230" for g in gains]
    ax.bar(range(len(gains)), gains, color=cols, width=0.7)
    ax.axhline(0, color="#555", lw=1)
    ax.set_xticks(range(len(gains)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("change in mAP (points)")
    ax.set_title(f"Effect of gated restoration ({model}); blue = better, orange = worse")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "restoration_gain.png", dpi=150)
    plt.close(fig)


def fig_examples(model="yolo11n", image_id="001026"):
    # hand-picked image: a scene with a few objects where the effect is visible.
    # it is an illustration, the numbers in the tables are what count
    from objdet.corruptions import corrupt
    from objdet.detector import Detector
    from objdet.restore import restore
    from objdet.voc import VOC_CLASSES, load_voc07_test

    anns = load_voc07_test("data", n=500, seed=0)
    ann = next(a for a in anns if a.image_id == image_id) if image_id else max(anns, key=lambda a: len(a.boxes))
    det = Detector(f"{model}.pt")
    img = cv2.imread(str(ann.path))
    corrs = ["gaussian_noise", "low_light", "haze"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for j, c in enumerate(corrs):
        x = corrupt(img, c, 4, ann.image_id)
        for i, (title, im) in enumerate([("raw", x), ("restored", restore(x)[0])]):
            dd = det.to_voc(det(im, conf=0.3))
            show = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()
            for x1, y1, x2, y2, s, k in dd:
                cv2.rectangle(show, (int(x1), int(y1)), (int(x2), int(y2)), (255, 215, 0), 2)
                cv2.putText(show, f"{VOC_CLASSES[int(k)]} {s:.2f}", (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 215, 0), 1, cv2.LINE_AA)
            axes[i, j].imshow(show)
            axes[i, j].set_title(f"{NICE[c]} (sev 4), {title}: {len(dd)} boxes", fontsize=9)
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "examples.jpg", dpi=90, pil_kwargs={"quality": 88})
    plt.close(fig)


def tables(d, models, corrs, sevs):
    lines = ["| model | clean | " + " | ".join(NICE[c] for c in corrs) + " | mean corrupted | rPC |",
             "|---|---|" + "---|" * len(corrs) + "---|---|"]
    for m in models:
        clean = float(d[(m, "clean", 0, "raw")]["mAP50_95"])
        per = [np.mean([float(d[(m, c, s, "raw")]["mAP50_95"]) for s in sevs]) for c in corrs]
        mpc = float(np.mean(per))
        lines.append(f"| {m} | {clean:.3f} | " + " | ".join(f"{p:.3f}" for p in per)
                     + f" | {mpc:.3f} | {mpc / clean:.2f} |")
    out = ["## mAP@[.5:.95] per corruption (mean over severities " + ", ".join(map(str, sevs)) + ")", ""] + lines

    out += ["", "## yolo11n, raw vs gated restoration (mAP@[.5:.95])", "",
            "| condition | raw | restored | change | restore ms/img | fired |", "|---|---|---|---|---|---|"]
    m = "yolo11n"
    for c, s in [("clean", 0)] + [(c, s) for c in corrs for s in sevs]:
        r, q = d[(m, c, s, "raw")], d[(m, c, s, "restored")]
        fired = {k[6:]: float(q[k]) for k in q if k.startswith("fired_") and float(q[k]) > 0}
        fired_s = ", ".join(f"{k} {v:.0%}" for k, v in sorted(fired.items(), key=lambda kv: -kv[1])) or "-"
        a, b = float(r["mAP50_95"]), float(q["mAP50_95"])
        name = "clean" if c == "clean" else f"{NICE[c]} {s}"
        out.append(f"| {name} | {a:.3f} | {b:.3f} | {100 * (b - a):+.1f} | {float(q['restore_ms']):.0f} | {fired_s} |")

    abl = [("low_light", "lift", "gamma lift + denoise"), ("motion_blur", "sharpen", "unsharp mask")]
    if all((m, c, sevs[0], mode) in d for c, mode, _ in abl):
        out += ["", "## Ablations that hurt (yolo11n, mAP@[.5:.95])", "",
                "| corruption | severity | raw | default restore | variant | variant mAP |", "|---|---|---|---|---|---|"]
        for c, mode, desc in abl:
            for s in sevs:
                out.append(f"| {NICE[c]} | {s} | {float(d[(m, c, s, 'raw')]['mAP50_95']):.3f} | "
                           f"{float(d[(m, c, s, 'restored')]['mAP50_95']):.3f} | {desc} | "
                           f"{float(d[(m, c, s, mode)]['mAP50_95']):.3f} |")
    (RES / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows, d = load()
    models = [m for m in COLORS if (m, "clean", 0, "raw") in d]
    corrs = [c for c in NICE if any(k[1] == c for k in d)]
    sevs = sorted({int(r["severity"]) for r in rows if int(r["severity"]) > 0})
    fig_degradation(d, models, corrs, sevs)
    if ("yolo11n", "clean", 0, "restored") in d:
        fig_restoration(d, corrs, sevs)
    tables(d, models, corrs, sevs)
    if "--examples" in sys.argv:
        fig_examples()


if __name__ == "__main__":
    main()
