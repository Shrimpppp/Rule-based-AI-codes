"""
Algorithm 1 - UNBALANCED rule-based classifier (Car Evaluation Dataset)

Few, single-attribute IF-THEN rules. Standalone: no other file needed.

Run:  python algorithm1_unbalanced.py
      (put car_evaluation.csv in the same folder as this script,
       or pass a path:  python algorithm1_unbalanced.py "C:/path/car_evaluation.csv")
"""
import csv
import os
import sys
from collections import Counter, defaultdict

COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CLASSES = ["unacc", "acc", "good", "vgood"]


# ----------------------------------------------------------------- data
def find_file():
    # 1) a path given on the command line (ignore Jupyter/Kaggle's "-f ..." args)
    for arg in sys.argv[1:]:
        if arg.lower().endswith((".csv", ".data", ".txt")) and os.path.exists(arg):
            return arg
    # 2) look in the usual places, including Kaggle's input folder
    try:
        folders = [os.path.dirname(os.path.abspath(__file__))]
    except NameError:                      # running inside a notebook
        folders = []
    folders += [os.getcwd(), "/kaggle/input", "/kaggle/working"]
    names = ("car_evaluation.csv", "car.data", "car_evaluation.data")
    for folder in folders:
        for root, _dirs, files in os.walk(folder):
            for name in names:
                if name in files:
                    return os.path.join(root, name)
    sys.exit("Dataset not found. On Kaggle: click 'Add Input' and add the "
             "Car Evaluation dataset, or set path manually in the code.")


def load_data(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            r = [x.strip() for x in r]
            if len(r) != 7 or r[0].lower() == "buying":   # skip blanks / header
                continue
            rows.append(dict(zip(COLUMNS, r)))
    return rows


# ------------------------------------------------- inference engine
class Rule:
    def __init__(self, name, condition, outcome):
        self.name = name
        self.condition = condition
        self.outcome = outcome


class InferenceEngine:
    """First-match-wins forward chaining over an ordered knowledge base."""

    def __init__(self, rules, default):
        self.rules = rules
        self.default = default

    def infer(self, car):
        for rule in self.rules:
            if rule.condition(car):
                return rule.outcome, rule.name
        return self.default, "DEFAULT"


# --------------------------------------------------- knowledge base
def build_knowledge_base():
    rules = [
        Rule("R1: IF safety=low THEN unacc",
             lambda c: c["safety"] == "low", "unacc"),
        Rule("R2: IF buying=vhigh THEN unacc",
             lambda c: c["buying"] == "vhigh", "unacc"),
        Rule("R3: IF maint=vhigh THEN unacc",
             lambda c: c["maint"] == "vhigh", "unacc"),
        Rule("R4: IF safety=high THEN good",
             lambda c: c["safety"] == "high", "good"),
    ]
    return InferenceEngine(rules, default="acc")


# ------------------------------------------------------- evaluation
def evaluate(engine, data):
    preds, fired = [], Counter()
    for car in data:
        p, rule = engine.infer(car)
        preds.append(p)
        fired[rule] += 1

    matrix = defaultdict(Counter)          # matrix[actual][predicted]
    for car, p in zip(data, preds):
        matrix[car["class"]][p] += 1

    accuracy = sum(c["class"] == p for c, p in zip(data, preds)) / len(data)

    per_class = {}
    for cls in CLASSES:
        tp = matrix[cls][cls]
        fp = sum(matrix[a][cls] for a in CLASSES if a != cls)
        fn = sum(matrix[cls][p] for p in CLASSES if p != cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[cls] = (prec, rec, f1)
    macro_f1 = sum(v[2] for v in per_class.values()) / len(CLASSES)

    # Acceptable vs unacceptable (value-conscious buyer view)
    tp = sum(1 for c, p in zip(data, preds) if c["class"] != "unacc" and p != "unacc")
    fp = sum(1 for c, p in zip(data, preds) if c["class"] == "unacc" and p != "unacc")
    fn = sum(1 for c, p in zip(data, preds) if c["class"] != "unacc" and p == "unacc")
    b_prec = tp / (tp + fp) if tp + fp else 0.0
    b_rec = tp / (tp + fn) if tp + fn else 0.0

    return {"accuracy": accuracy, "macro_f1": macro_f1, "per_class": per_class,
            "matrix": matrix, "fired": fired, "fp": fp,
            "acc_prec": b_prec, "acc_rec": b_rec}


def report(title, engine, res):
    print("=" * 70)
    print(title)
    print("=" * 70)
    print("Number of rules :", len(engine.rules))
    print("Accuracy        : %.3f" % res["accuracy"])
    print("Macro F1        : %.3f" % res["macro_f1"])
    print("Acceptable-car precision / recall: %.3f / %.3f"
          % (res["acc_prec"], res["acc_rec"]))
    print("Unacceptable cars wrongly called acceptable:", res["fp"])
    print("\nPer-class precision / recall / F1:")
    for cls, (p, r, f) in res["per_class"].items():
        print("  %-6s %.3f  %.3f  %.3f" % (cls, p, r, f))
    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print("        " + "".join("%8s" % c for c in CLASSES))
    for a in CLASSES:
        print("  %-6s" % a + "".join("%8d" % res["matrix"][a][p] for p in CLASSES))
    print("\nRule firing counts (transparency):")
    for name, n in res["fired"].most_common():
        print("  %5d  %s" % (n, name))
    print()


def explain(engine, car):
    out, rule = engine.infer(car)
    print("Car:", {k: v for k, v in car.items() if k != "class"})
    print("  -> predicted %s (actual %s) because %s" % (out, car["class"], rule))


if __name__ == "__main__":
    path = find_file()
    data = load_data(path)
    if not data:
        sys.exit("No car rows found in %s - is this the Car Evaluation file?" % path)
    print("Loaded %d cars from %s" % (len(data), path))
    print("Class distribution:", dict(Counter(c["class"] for c in data)), "\n")

    engine = build_knowledge_base()
    report("ALGORITHM 1 - Unbalanced rule set", engine, evaluate(engine, data))

    print("Example explanations:")
    for car in (data[0], data[len(data) // 2], data[-1]):
        explain(engine, car)
