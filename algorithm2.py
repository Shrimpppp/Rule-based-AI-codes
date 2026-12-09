"""
Algorithm 2 - BALANCED rule-based car evaluator (terminal program)

Standalone. Run in a terminal with:   python algorithm2_terminal.py

Menu:
  1) Evaluate a car   - choose each attribute, get a rating + the rule that fired
  2) Show all rules   - print the knowledge base
  3) Test on dataset  - accuracy / macro F1 on car_evaluation.csv (optional)
  4) Quit
"""
import csv
import os
import sys
from collections import Counter, defaultdict

COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CLASSES = ["unacc", "acc", "good", "vgood"]

# Allowed values for each attribute (shown to the user as numbered choices)
OPTIONS = {
    "buying":   ["vhigh", "high", "med", "low"],
    "maint":    ["vhigh", "high", "med", "low"],
    "doors":    ["2", "3", "4", "5more"],
    "persons":  ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety":   ["low", "med", "high"],
}
LABELS = {
    "buying":   "Buying price",
    "maint":    "Maintenance cost",
    "doors":    "Number of doors",
    "persons":  "Number of persons (seats)",
    "lug_boot": "Luggage boot size",
    "safety":   "Safety rating",
}
MEANING = {
    "unacc": "UNACCEPTABLE - not recommended",
    "acc":   "ACCEPTABLE - a reasonable choice",
    "good":  "GOOD - a strong choice",
    "vgood": "VERY GOOD - an excellent choice",
}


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
        return self.default, "DEFAULT (no rule matched)"


# --------------------------------------------------- knowledge base
PRICE_SCORE = {"vhigh": 0, "high": 1, "med": 2, "low": 3}
DOORS_SCORE = {"2": 0, "3": 1, "4": 2, "5more": 2}
PERSONS_SCORE = {"2": 0, "4": 1, "more": 2}
BOOT_SCORE = {"small": 0, "med": 1, "big": 2}


def price_score(c):      # 0 (expensive) .. 6 (cheap)
    return PRICE_SCORE[c["buying"]] + PRICE_SCORE[c["maint"]]


def comfort_score(c):    # 0 .. 6
    return (DOORS_SCORE[c["doors"]] + PERSONS_SCORE[c["persons"]]
            + BOOT_SCORE[c["lug_boot"]])


def build_knowledge_base():
    rules = [
        # Knock-out rules: one fatal flaw makes the car unacceptable
        Rule("K1: IF safety=low THEN unacc",
             lambda c: c["safety"] == "low", "unacc"),
        Rule("K2: IF persons=2 THEN unacc",
             lambda c: c["persons"] == "2", "unacc"),
        Rule("K3: IF price_score<=1 THEN unacc (too expensive overall)",
             lambda c: price_score(c) <= 1, "unacc"),
        # Balanced scoring rules (price vs comfort vs safety)
        Rule("B1: IF safety=high AND price_score>=5 AND comfort_score>=5 THEN vgood",
             lambda c: c["safety"] == "high" and price_score(c) >= 5
             and comfort_score(c) >= 5, "vgood"),
        Rule("B2: IF safety=high AND price_score>=4 AND comfort_score>=4 THEN good",
             lambda c: c["safety"] == "high" and price_score(c) >= 4
             and comfort_score(c) >= 4, "good"),
        Rule("B3: IF safety=med AND price_score>=5 AND comfort_score>=5 THEN good",
             lambda c: c["safety"] == "med" and price_score(c) >= 5
             and comfort_score(c) >= 5, "good"),
        Rule("B4: IF comfort_score<=2 THEN unacc (too little space)",
             lambda c: comfort_score(c) <= 2, "unacc"),
        Rule("B5: IF price_score>=2 AND comfort_score>=3 THEN acc",
             lambda c: price_score(c) >= 2 and comfort_score(c) >= 3, "acc"),
    ]
    return InferenceEngine(rules, default="unacc")


# ------------------------------------------------------ user input
def ask_choice(attribute):
    """Ask for one attribute. Accepts the option number or the word itself."""
    opts = OPTIONS[attribute]
    print("\n%s:" % LABELS[attribute])
    for i, o in enumerate(opts, 1):
        print("  %d) %s" % (i, o))
    while True:
        raw = input("Choose 1-%d: " % len(opts)).strip().lower()
        if raw.isdigit() and 1 <= int(raw) <= len(opts):
            return opts[int(raw) - 1]
        if raw in opts:
            return raw
        print("  Invalid choice, please try again.")


def evaluate_one_car(engine):
    car = {attr: ask_choice(attr) for attr in OPTIONS}
    rating, rule = engine.infer(car)
    print("\n" + "-" * 60)
    print("Your car:", ", ".join("%s=%s" % (k, v) for k, v in car.items()))
    print("Price score  : %d / 6   (higher = cheaper)" % price_score(car))
    print("Comfort score: %d / 6   (higher = roomier)" % comfort_score(car))
    print("\nRESULT : %s" % MEANING[rating])
    print("REASON : %s" % rule)
    print("-" * 60)


def show_rules(engine):
    print("\nKnowledge base (checked top to bottom, first match wins):")
    for r in engine.rules:
        print("  " + r.name)
    print("  DEFAULT: unacc (no rule matched)")
    print("\nprice_score   = buying + maint      (vhigh=0, high=1, med=2, low=3 each)")
    print("comfort_score = doors + persons + boot")
    print("  doors: 2=0, 3=1, 4/5more=2 | persons: 2=0, 4=1, more=2 | boot: small=0, med=1, big=2")


# ------------------------------------------------- dataset testing
def find_dataset():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("car_evaluation.csv", "car.data", "car_evaluation.data"):
        for folder in (here, os.getcwd()):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return path
    return None


def load_data(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            r = [x.strip() for x in r]
            if len(r) != 7 or r[0].lower() == "buying":
                continue
            rows.append(dict(zip(COLUMNS, r)))
    return rows


def test_on_dataset(engine):
    path = find_dataset()
    if path is None:
        path = input("Dataset not found automatically. Enter the path to "
                     "car_evaluation.csv (or press Enter to cancel): ").strip().strip('"')
        if not path or not os.path.exists(path):
            print("Cancelled - file not found.")
            return
    data = load_data(path)
    if not data:
        print("No car rows found in that file.")
        return

    matrix = defaultdict(Counter)
    fired = Counter()
    for car in data:
        pred, rule = engine.infer(car)
        matrix[car["class"]][pred] += 1
        fired[rule] += 1

    correct = sum(matrix[c][c] for c in CLASSES)
    f1s = []
    print("\nLoaded %d cars from %s" % (len(data), path))
    print("Accuracy: %.3f" % (correct / len(data)))
    print("\nClass    Precision  Recall   F1")
    for cls in CLASSES:
        tp = matrix[cls][cls]
        fp = sum(matrix[a][cls] for a in CLASSES if a != cls)
        fn = sum(matrix[cls][p] for p in CLASSES if p != cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print("%-8s %.3f      %.3f    %.3f" % (cls, prec, rec, f1))
    print("Macro F1: %.3f" % (sum(f1s) / len(f1s)))

    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print("        " + "".join("%8s" % c for c in CLASSES))
    for a in CLASSES:
        print("%-8s" % a + "".join("%8d" % matrix[a][p] for p in CLASSES))
    print("\nRule firing counts:")
    for name, n in fired.most_common():
        print("  %5d  %s" % (n, name))


# --------------------------------------------------------------- main
def main():
    engine = build_knowledge_base()
    print("=" * 60)
    print(" Car Evaluator - Algorithm 2 (balanced rule-based AI)")
    print("=" * 60)
    while True:
        print("\n1) Evaluate a car")
        print("2) Show all rules")
        print("3) Test on dataset")
        print("4) Quit")
        try:
            choice = input("Choose 1-4: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        try:
            if choice == "1":
                evaluate_one_car(engine)
            elif choice == "2":
                show_rules(engine)
            elif choice == "3":
                test_on_dataset(engine)
            elif choice == "4":
                print("Goodbye!")
                return
            else:
                print("Please enter 1, 2, 3 or 4.")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return


if __name__ == "__main__":
    main()
