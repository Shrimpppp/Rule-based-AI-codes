"""
Graphs for the rule-based AI paper (Car Evaluation Dataset)
Compares Algorithm 1 (unbalanced rules) with Algorithm 2 (balanced rules).

Standalone: runs in a terminal or a Kaggle notebook cell.
Needs car_evaluation.csv (same folder, or added under Kaggle 'Add Input').
Saves 4 PNG files next to the script (or in the working folder) and shows them.

Figures
  fig1_overall_metrics.png    accuracy, macro F1, acceptable-car precision/recall
  fig2_per_class_f1.png       F1 for each rating class
  fig3_confusion_matrices.png actual vs predicted ratings, both algorithms
  fig4_rule_firing.png        how often each rule decided a car (transparency)
"""
import csv
import os
import sys
import textwrap
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CLASSES = ["unacc", "acc", "good", "vgood"]

# ---- colours (validated categorical slots 1-2 + blue sequential ramp) -------
C_ALG1 = "#257de0"      # blue   -> Algorithm 1 (unbalanced)
C_ALG2 = "#f47230"      # orange -> Algorithm 2 (balanced)
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# =========================== data + rule engines ============================
def find_file():
    for arg in sys.argv[1:]:
        if arg.lower().endswith((".csv", ".data", ".txt")) and os.path.exists(arg):
            return arg
    try:
        folders = [os.path.dirname(os.path.abspath(__file__))]
    except NameError:
        folders = []
    folders += [os.getcwd(), "/kaggle/input", "/kaggle/working"]
    for folder in folders:
        for root, _d, files in os.walk(folder):
            for name in ("car_evaluation.csv", "car.data", "car_evaluation.data"):
                if name in files:
                    return os.path.join(root, name)
    sys.exit("Dataset not found. Add car_evaluation.csv next to this script "
             "(or under Kaggle 'Add Input').")


def load_data(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            r = [x.strip() for x in r]
            if len(r) == 7 and r[0].lower() != "buying":
                rows.append(dict(zip(COLUMNS, r)))
    return rows


class Rule:
    def __init__(self, name, condition, outcome):
        self.name, self.condition, self.outcome = name, condition, outcome


class InferenceEngine:
    def __init__(self, rules, default):
        self.rules, self.default = rules, default

    def infer(self, car):
        for r in self.rules:
            if r.condition(car):
                return r.outcome, r.name
        return self.default, "DEFAULT"


def build_unbalanced():
    return InferenceEngine([
        Rule("R1: IF safety=low THEN unacc", lambda c: c["safety"] == "low", "unacc"),
        Rule("R2: IF buying=vhigh THEN unacc", lambda c: c["buying"] == "vhigh", "unacc"),
        Rule("R3: IF maint=vhigh THEN unacc", lambda c: c["maint"] == "vhigh", "unacc"),
        Rule("R4: IF safety=high THEN good", lambda c: c["safety"] == "high", "good"),
    ], default="acc")


PRICE = {"vhigh": 0, "high": 1, "med": 2, "low": 3}
DOORS = {"2": 0, "3": 1, "4": 2, "5more": 2}
PERSONS = {"2": 0, "4": 1, "more": 2}
BOOT = {"small": 0, "med": 1, "big": 2}


def price_score(c):
    return PRICE[c["buying"]] + PRICE[c["maint"]]


def comfort_score(c):
    return DOORS[c["doors"]] + PERSONS[c["persons"]] + BOOT[c["lug_boot"]]


def build_balanced():
    return InferenceEngine([
        Rule("K1: IF safety=low THEN unacc", lambda c: c["safety"] == "low", "unacc"),
        Rule("K2: IF persons=2 THEN unacc", lambda c: c["persons"] == "2", "unacc"),
        Rule("K3: IF price_score<=1 THEN unacc", lambda c: price_score(c) <= 1, "unacc"),
        Rule("B1: IF safety=high AND price>=5 AND comfort>=5 THEN vgood",
             lambda c: c["safety"] == "high" and price_score(c) >= 5
             and comfort_score(c) >= 5, "vgood"),
        Rule("B2: IF safety=high AND price>=4 AND comfort>=4 THEN good",
             lambda c: c["safety"] == "high" and price_score(c) >= 4
             and comfort_score(c) >= 4, "good"),
        Rule("B3: IF safety=med AND price>=5 AND comfort>=5 THEN good",
             lambda c: c["safety"] == "med" and price_score(c) >= 5
             and comfort_score(c) >= 5, "good"),
        Rule("B4: IF comfort_score<=2 THEN unacc", lambda c: comfort_score(c) <= 2, "unacc"),
        Rule("B5: IF price>=2 AND comfort>=3 THEN acc",
             lambda c: price_score(c) >= 2 and comfort_score(c) >= 3, "acc"),
    ], default="unacc")


def evaluate(engine, data):
    matrix = defaultdict(Counter)
    fired = Counter()
    for car in data:
        p, rule = engine.infer(car)
        matrix[car["class"]][p] += 1
        fired[rule] += 1
    acc = sum(matrix[c][c] for c in CLASSES) / len(data)
    f1 = {}
    for cls in CLASSES:
        tp = matrix[cls][cls]
        fp = sum(matrix[a][cls] for a in CLASSES if a != cls)
        fn = sum(matrix[cls][p] for p in CLASSES if p != cls)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1[cls] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    # acceptable (anything but unacc) vs unacceptable
    tp = sum(matrix[a][p] for a in CLASSES if a != "unacc" for p in CLASSES if p != "unacc")
    fp = sum(matrix["unacc"][p] for p in CLASSES if p != "unacc")
    fn = sum(matrix[a]["unacc"] for a in CLASSES if a != "unacc")
    return {"accuracy": acc, "macro_f1": sum(f1.values()) / 4, "f1": f1,
            "acc_prec": tp / (tp + fp), "acc_rec": tp / (tp + fn),
            "matrix": matrix, "fired": fired, "n_rules": len(engine.rules)}


# =============================== plotting ===================================
def style_axes(ax, ylabel=None):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    if ylabel:
        ax.set_ylabel(ylabel)


def grouped_bars(ax, labels, v1, v2, ylabel):
    w = 0.36
    xs = range(len(labels))
    b1 = ax.bar([x - w / 2 - 0.01 for x in xs], v1, w, color=C_ALG1,
                label="Algorithm 1: unbalanced (4 rules)")
    b2 = ax.bar([x + w / 2 + 0.01 for x in xs], v2, w, color=C_ALG2,
                label="Algorithm 2: balanced (8 rules)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    "%.2f" % b.get_height(), ha="center", va="bottom",
                    fontsize=9, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    style_axes(ax, ylabel)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=2, fontsize=9)


def fig_overall(r1, r2, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels = ["Accuracy", "Macro F1", "Acceptable-car\nprecision", "Acceptable-car\nrecall"]
    grouped_bars(ax, labels,
                 [r1["accuracy"], r1["macro_f1"], r1["acc_prec"], r1["acc_rec"]],
                 [r2["accuracy"], r2["macro_f1"], r2["acc_prec"], r2["acc_rec"]], "Score")
    ax.set_title("Overall performance: balancing the rule set improves every metric",
                 loc="left", fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def fig_per_class(r1, r2, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    grouped_bars(ax, CLASSES, [r1["f1"][c] for c in CLASSES],
                 [r2["f1"][c] for c in CLASSES], "F1 score")
    ax.set_xlabel("Actual rating class", color=INK2)
    ax.set_title("F1 by rating class: the rare classes (good, vgood) remain the hardest",
                 loc="left", fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def fig_confusion(r1, r2, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, res, title in ((axes[0], r1, "Algorithm 1: unbalanced"),
                           (axes[1], r2, "Algorithm 2: balanced")):
        m = res["matrix"]
        for i, a in enumerate(CLASSES):
            total = sum(m[a].values())
            for j, p in enumerate(CLASSES):
                n = m[a][p]
                share = n / total if total else 0
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=SEQ(share * 0.95 + 0.02),
                                           edgecolor="white", linewidth=2))
                ax.text(j + 0.5, i + 0.5, str(n), ha="center", va="center", fontsize=11,
                        fontweight="bold" if i == j else "normal",
                        color="white" if share > 0.45 else INK)
        ax.set_xlim(0, 4)
        ax.set_ylim(4, 0)
        ax.set_xticks([x + 0.5 for x in range(4)])
        ax.set_xticklabels(CLASSES)
        ax.set_yticks([y + 0.5 for y in range(4)])
        ax.set_yticklabels(CLASSES)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Predicted rating")
        ax.set_ylabel("Actual rating")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=34)
    fig.text(0.5, 0.015, "Cell label = number of cars. Shade = share of that actual class "
             "(darker = larger share). Correct predictions lie on the diagonal.",
             ha="center", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)


def fig_rules(r1, r2, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, res, title, colour in ((axes[0], r1, "Algorithm 1: unbalanced", C_ALG1),
                                   (axes[1], r2, "Algorithm 2: balanced", C_ALG2)):
        items = res["fired"].most_common()
        names = [textwrap.fill(n, 44) for n, _ in items]
        vals = [v for _, v in items]
        ys = range(len(items))
        ax.barh(list(ys), vals, color=colour, height=0.62)
        for y, v in zip(ys, vals):
            ax.text(v + max(vals) * 0.01, y, str(v), va="center", fontsize=9, color=INK)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(names, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.12)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("Cars decided by the rule (out of 1,728)")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=10)
    fig.suptitle("Rule firing counts: every prediction traces back to one named rule",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    path = find_file()
    data = load_data(path)
    print("Loaded %d cars from %s" % (len(data), path))
    r1 = evaluate(build_unbalanced(), data)
    r2 = evaluate(build_balanced(), data)

    try:
        folder = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        folder = os.getcwd()
    if not os.access(folder, os.W_OK):          # e.g. read-only Kaggle input
        folder = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()

    fig_overall(r1, r2, os.path.join(folder, "fig1_overall_metrics.png"))
    fig_per_class(r1, r2, os.path.join(folder, "fig2_per_class_f1.png"))
    fig_confusion(r1, r2, os.path.join(folder, "fig3_confusion_matrices.png"))
    fig_rules(r1, r2, os.path.join(folder, "fig4_rule_firing.png"))
    print("Saved 4 figures in", folder)
    plt.show()
