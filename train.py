"""Train baseline + alternative ticket classifiers on CPU with zero data leakage.

- clean_text() is a stateless per-row function (nothing is fitted on test data)
- fixed stratified 80/20 split, random_state=42
- TfidfVectorizer lives inside each Pipeline and is fitted on X_train only
- winner is chosen by 5-fold CV macro-F1 on the TRAIN split (test set is never used to choose)
"""
import argparse
import csv
import datetime
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from common import (CATEGORIES, MIN_CONFIDENCE, MIN_MARGIN, MIN_VOCAB_COVERAGE, MODEL_PATH,
                    ROOT, clean_text, make_bundle, predict_ticket)

SEED = 42
BASELINE = "TF-IDF + Logistic Regression"
ALTERNATIVE = "TF-IDF + Calibrated LinearSVC"
REPORTS = ROOT / "reports"


PARAMS_PATH = REPORTS / "best_params.json"
HISTORY_PATH = REPORTS / "run_history.csv"
GAP_LIMIT = 0.04      # train F1 minus CV F1 above this = overfit (even mild)
TRAIN_FLOOR = 0.90    # train F1 below this = underfit
DEFAULT_PARAMS = {
    BASELINE: {"ngram_max": 2, "min_df": 1, "use_char": False, "C": 10.0},
    ALTERNATIVE: {"ngram_max": 2, "min_df": 1, "use_char": False, "C": 0.5},
}


def load_params(use_tuned=True):
    """Defaults, overridden by reports/best_params.json (written by tune.py) when present."""
    params = {n: dict(p) for n, p in DEFAULT_PARAMS.items()}
    if use_tuned and PARAMS_PATH.exists():
        saved = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        for n in params:
            params[n].update(saved.get(n, {}))
    return params


def build_pipeline(name, p):
    word = TfidfVectorizer(ngram_range=(1, p["ngram_max"]), sublinear_tf=True, min_df=p["min_df"])
    if p["use_char"]:  # character n-grams make the model robust to typos / shorthand
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        tfidf = FeatureUnion([("word", word), ("char", char)])
    else:
        tfidf = word
    if name == BASELINE:
        clf = LogisticRegression(C=p["C"], max_iter=3000)
    else:
        clf = CalibratedClassifierCV(LinearSVC(C=p["C"], max_iter=5000), method="sigmoid", cv=5)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def load_split():
    """Fixed stratified 80/20 split (random_state=42). Returns df and cleaned/raw text arrays."""
    df = pd.read_csv(ROOT / "data" / "tickets.csv")
    df["clean"] = df["text"].map(clean_text)
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, stratify=df["category"], random_state=SEED)
    return (df, df.loc[train_idx, "clean"].tolist(), df.loc[train_idx, "category"].to_numpy(),
            df.loc[test_idx, "clean"].tolist(), df.loc[test_idx, "category"].to_numpy(),
            df.loc[test_idx, "text"].tolist())


def fit_verdict(train_f1, cv_f1):
    gap = train_f1 - cv_f1
    if train_f1 < TRAIN_FLOOR:
        return "UNDERFITTING (high bias): add features (char n-grams, bigrams) or raise C"
    if gap > 0.08:
        return "OVERFITTING (high variance): lower C, raise min_df, or add more varied data"
    if gap > GAP_LIMIT:
        return "MILD OVERFIT: train is clearly above CV; lower C or add char n-grams"
    return "GOOD FIT (train and CV scores agree)"


def explain_fit(train_f1, cv_f1, test_acc=None, n_test=None):
    """Plain-language reason for the verdict, ready to say out loud in the review."""
    gap = train_f1 - cv_f1
    if train_f1 < TRAIN_FLOOR:
        why = (f"Train {train_f1:.1%} is itself low, so the model is too simple to learn the patterns "
               "(high bias). Fix: char n-grams, bigrams or a larger C.")
    elif gap > GAP_LIMIT:
        why = (f"Train {train_f1:.1%} vs CV {cv_f1:.1%} (gap {gap:.1%}). A linear model on thousands of sparse "
               "word features can always separate 320 training tickets, so train hits ~100%. On unseen folds "
               "it must guess the ~14% mixed-intent tickets that even a human would split between two "
               "departments, so the gap is mostly label ambiguity plus some memorised phrasing. "
               "Fix: lower C, add char n-grams, or add more varied data.")
    else:
        why = (f"Train {train_f1:.1%} and CV {cv_f1:.1%} are within {GAP_LIMIT:.0%} (gap {gap:.1%}), so the model "
               "learned real patterns instead of memorising. The remaining error comes from the ~14% "
               "mixed-intent tickets that are ambiguous by design, so no model can reach 100%.")
    if test_acc is not None:
        d = test_acc - cv_f1
        why += (f" Test {test_acc:.1%} differs from CV by {d:+.1%}; the test set has only {n_test} tickets, so one "
                f"ticket is {100 / n_test:.2f} points and a difference under 5 points is noise, which is why CV is the "
                "number to trust.")
    return why


def read_history():
    if not HISTORY_PATH.exists():
        return []
    with HISTORY_PATH.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_history(results, winner):
    new_file = not HISTORY_PATH.exists()
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with HISTORY_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["time", "model", "winner", "params", "train_f1", "cv_f1", "test_acc", "test_f1"])
        for n, r in results.items():
            w.writerow([stamp, n, n == winner, json.dumps(r["params"], sort_keys=True), round(r["tr_f1"], 4),
                        round(r["cv"], 4), round(r["acc"], 4), round(r["f1"], 4)])


def print_scoreboard(results, winner, n_test):
    print("\n=== SCOREBOARD (percentages) ===")
    print(f"{'Model':<34}{'Train F1':>9}{'CV F1':>8}{'Test Acc':>10}{'Test F1':>9}{'Gap':>7}  Verdict")
    for n, r in results.items():
        star = " *" if n == winner else ""
        print(f"{n + star:<34}{r['tr_f1']:>9.1%}{r['cv']:>8.1%}{r['acc']:>10.1%}{r['f1']:>9.1%}"
              f"{r['tr_f1'] - r['cv']:>7.1%}  {fit_verdict(r['tr_f1'], r['cv']).split(' (')[0]}")
    print("  (* = winner)")
    for n, r in results.items():
        print(f"\n  {n}\n    why: {explain_fit(r['tr_f1'], r['cv'], r['acc'], n_test)}")


def readiness(results, winner, stab_mean, stab_std, prev_rows):
    """Submission checklist. Needs two identical runs to prove the pipeline is reproducible."""
    w = results[winner]
    key = json.dumps(w["params"], sort_keys=True)
    same = [r for r in prev_rows if r["model"] == winner and r["params"] == key
            and abs(float(r["cv_f1"]) - round(w["cv"], 4)) < 1e-4
            and abs(float(r["test_acc"]) - round(w["acc"], 4)) < 1e-4]
    checks = [
        ("Winner is a GOOD FIT (train-CV gap <= 4 points, train >= 90%)",
         fit_verdict(w["tr_f1"], w["cv"]).startswith("GOOD FIT")),
        ("Winner CV macro-F1 >= 90%", w["cv"] >= 0.90),
        ("Test accuracy within 5 points of CV", abs(w["acc"] - w["cv"]) <= 0.05),
        (f"Repeated 5x3 CV is stable (mean {stab_mean:.1%}, std {stab_std:.1%} <= 3 points)", stab_std <= 0.03),
        (f"Reproducible: identical to a previous run ({len(same)} earlier match)", len(same) >= 1),
    ]
    print("\n=== READY-TO-SUBMIT CHECK ===")
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    loser_ok = all(fit_verdict(r["tr_f1"], r["cv"]).startswith("GOOD FIT") for r in results.values())
    print(f"  [INFO] Both models GOOD FIT: {loser_ok} (the baseline may keep a small gap; the 'why' line above explains it)")
    if all(ok for _, ok in checks):
        print("  -> READY. Numbers are final: quote them in README, report and demo.")
    else:
        print("  -> NOT READY. Read the 'why' lines above, run `python tune.py` then `python train.py` again.")
        if not checks[-1][1]:
            print("     (If only the reproducibility line fails, just run `python train.py` once more.)")
    return checks


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tuned", action="store_true", help="ignore reports/best_params.json, use defaults")
    return ap.parse_args()


def term_stats(x_train, y_train):
    """Per-class document frequency of each word, computed on TRAIN data only."""
    stats = {c: {} for c in CATEGORIES}
    counts = {c: 0 for c in CATEGORIES}
    for text, label in zip(x_train, y_train):
        counts[label] += 1
        for tok in set(text.split()):
            stats[label][tok] = stats[label].get(tok, 0) + 1
    return stats, counts


def explain_error(clean, true, pred, probs, stats, counts, flagged):
    toks = {t for t in clean.split() if t not in ENGLISH_STOP_WORDS}

    def share(c, t):
        return stats[c].get(t, 0) / counts[c]

    def cues(a, b):
        scored = [(share(a, t) - share(b, t), t) for t in toks if share(a, t) > share(b, t)]
        return [t for _, t in sorted(scored, reverse=True)[:3]]

    pred_cues, true_cues = cues(pred, true), cues(true, pred)
    msg = (f"Words {pred_cues or 'none'} occur in a larger share of '{pred}' training tickets, "
           f"while the words pointing to '{true}' are "
           f"{true_cues or 'absent (typo, shorthand or generic wording)'}. "
           f"Probability {probs[pred]:.2f} for '{pred}' vs {probs[true]:.2f} for '{true}'. "
           "Cause: cross-department overlap in the wording; ")
    msg += ("the confidence gate routes this ticket to manual review."
            if flagged else
            "the model was confidently wrong, so the gate does not catch it (known limitation of threshold gating).")
    return msg


def draw_confusion(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, (name, r) in zip(axes, results.items()):
        cm = r["cm"]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CATEGORIES, rotation=30, ha="right")
        ax.set_yticklabels(CATEGORIES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{name}\nacc={r['acc']:.3f}  macro-F1={r['f1']:.3f}", fontsize=10)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.suptitle("Confusion matrices on the held-out test set", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_architecture(path):
    fig, ax = plt.subplots(figsize=(17, 6.2))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    train = ["data/tickets.csv\n600 labelled tickets", "clean_text()\nlowercase, normalise,\nstrip punctuation",
             "Stratified 80/20 split\nrandom_state=42", "TF-IDF (tuned n-grams)\nfitted on X_train only",
             "LogReg vs Calibrated\nLinearSVC (5-fold CV\npicks winner)", "models/\nticket_classifier\n.joblib"]
    serve = ["Browser UI / JSON\nclient", "FastAPI\nPOST /predict", "Pydantic\nTicketRequest",
             "Loaded pipeline\npredict_proba()", f"Confidence gate\nconf<{MIN_CONFIDENCE} | margin<{MIN_MARGIN}\n| OOV / empty",
             "Pydantic\nPredictionResponse\n-> UI / JSON"]

    def row(items, y, color):
        spans = []
        for i, txt in enumerate(items):
            x = 0.3 + i * 2.8
            ax.add_patch(FancyBboxPatch((x, y), 2.3, 1.3, boxstyle="round,pad=0.05,rounding_size=0.15",
                                        fc=color, ec="#444444", lw=1.2))
            ax.text(x + 1.15, y + 0.65, txt, ha="center", va="center", fontsize=8.5)
            spans.append((x, x + 2.3))
        for a, b in zip(spans, spans[1:]):
            ax.annotate("", xy=(b[0], y + 0.65), xytext=(a[1], y + 0.65),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5))
        return spans

    ax.text(0.3, 5.8, "TRAINING PIPELINE  (generate_data.py -> train.py)", fontsize=11, fontweight="bold",
            color="#1a73e8")
    ax.text(0.3, 2.85, "SERVING PIPELINE  (app.py)", fontsize=11, fontweight="bold", color="#188038")
    row(train, 4.2, "#e8f0fe")
    row(serve, 1.2, "#e6f4ea")
    ax.annotate("", xy=(0.3 + 3 * 2.8 + 1.15, 2.5), xytext=(0.3 + 5 * 2.8 + 1.15, 4.2),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, ls="--", color="#d93025"))
    ax.text(12.6, 3.4, "loaded once at startup", fontsize=9, color="#d93025", ha="center")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    params = load_params(use_tuned=not parse_args().no_tuned)
    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    df, x_train, y_train, x_test, y_test, raw_test = load_split()
    print(f"Train={len(x_train)}  Test={len(x_test)}  (stratified, random_state={SEED})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name in (BASELINE, ALTERNATIVE):
        p = params[name]
        cv = cross_val_score(build_pipeline(name, p), x_train, y_train, cv=skf, scoring="f1_macro").mean()
        pipe = build_pipeline(name, p).fit(x_train, y_train)
        classes = list(pipe.classes_)
        proba = pipe.predict_proba(x_test)
        pred = np.array([classes[i] for i in proba.argmax(axis=1)])
        results[name] = dict(
            pipe=pipe, proba=proba, pred=pred, cv=float(cv), params=p,
            tr_f1=float(f1_score(y_train, pipe.predict(x_train), average="macro")),
            acc=float(accuracy_score(y_test, pred)),
            f1=float(f1_score(y_test, pred, average="macro")),
            cm=confusion_matrix(y_test, pred, labels=CATEGORIES),
            report=classification_report(y_test, pred, labels=CATEGORIES, output_dict=True, zero_division=0),
        )

    winner = max(results, key=lambda n: results[n]["cv"])  # ties keep the simpler baseline
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    stab = cross_val_score(build_pipeline(winner, results[winner]["params"]), x_train, y_train, cv=rskf,
                           scoring="f1_macro")
    stab_mean, stab_std = float(stab.mean()), float(stab.std())
    bundles = {n: make_bundle(r["pipe"], n) for n, r in results.items()}
    stats, counts = term_stats(x_train, y_train)

    # Gate behaviour on the test set for the winning model
    gate = [predict_ticket(t, bundles[winner]) for t in raw_test]
    wrong = results[winner]["pred"] != y_test
    flagged = np.array([g["manual_review"] for g in gate])
    gate_summary = {
        "test_errors": int(wrong.sum()),
        "errors_flagged_for_review": int((wrong & flagged).sum()),
        "correct_but_flagged": int((~wrong & flagged).sum()),
        "total_flagged": int(flagged.sum()),
        "test_size": len(y_test),
    }

    # Misclassified examples: winner first, then the other model, then near-misses
    examples = []

    def add_example(name, i, kind):
        r = results[name]
        g = predict_ticket(raw_test[i], bundles[name])
        classes = list(r["pipe"].classes_)
        probs = {c: float(p) for c, p in zip(classes, r["proba"][i])}
        true, pred = str(y_test[i]), str(r["pred"][i])
        expl = (explain_error(x_test[i], true, pred, probs, stats, counts, g["manual_review"])
                if kind == "misclassified" else
                f"Correct but borderline: probability {probs[pred]:.2f} for '{pred}' with a low top-2 margin.")
        examples.append(dict(kind=kind, model=name, text=raw_test[i], true_label=true, predicted_label=pred,
                             confidence=round(probs[pred], 4), manual_review=g["manual_review"],
                             review_reason=g["review_reason"], explanation=expl))

    for name in [winner] + [n for n in results if n != winner]:
        for i in np.where(results[name]["pred"] != y_test)[0]:
            if len(examples) >= 6 or any(e["text"] == raw_test[i] for e in examples):
                continue
            if name == winner or len(examples) < 3:
                add_example(name, int(i), "misclassified")
    if len(examples) < 3:
        proba = results[winner]["proba"]
        margins = np.sort(proba, axis=1)[:, -1] - np.sort(proba, axis=1)[:, -2]
        for i in np.argsort(margins):
            if len(examples) >= 3:
                break
            if results[winner]["pred"][i] == y_test[i]:
                add_example(winner, int(i), "near_miss")

    draw_confusion(results, REPORTS / "confusion_matrix.png")
    draw_architecture(REPORTS / "system_architecture.png")
    joblib.dump(bundles[winner], MODEL_PATH, compress=3)

    metrics = {
        "dataset": {"total": len(df), "per_class": int(len(df) // 4), "train": len(x_train), "test": len(x_test),
                    "split": "stratified 80/20, random_state=42"},
        "models": {n: {"accuracy": r["acc"], "macro_f1": r["f1"], "cv_macro_f1_train_only": r["cv"], "train_macro_f1": r["tr_f1"], "params": r["params"],
                       "confusion_matrix": r["cm"].tolist(), "labels": CATEGORIES,
                       "per_class": r["report"]} for n, r in results.items()},
        "winner": winner,
        "stability_5x3_cv": {"mean": stab_mean, "std": stab_std},
        "fit_diagnosis": {n: {"verdict": fit_verdict(r["tr_f1"], r["cv"]), "why": explain_fit(r["tr_f1"], r["cv"], r["acc"], len(y_test))} for n, r in results.items()},
        "selection_rule": "highest 5-fold CV macro-F1 on the training split (test set never used for selection)",
        "confidence_gate": {"min_confidence": MIN_CONFIDENCE, "min_margin": MIN_MARGIN,
                            "min_vocab_coverage": MIN_VOCAB_COVERAGE},
        "gate_on_test": gate_summary,
        "misclassified_examples": examples,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== HELD-OUT TEST RESULTS ===")
    tuned = PARAMS_PATH.exists() and not parse_args().no_tuned
    print(f"Hyper-parameters: {'TUNED (reports/best_params.json)' if tuned else 'DEFAULTS'}")
    print(f"{'Model':<34}{'TrainF1':>8}{'CV F1':>8}{'TestAcc':>9}{'TestF1':>8}{'Gap':>7}")
    for n, r in results.items():
        print(f"{n:<34}{r['tr_f1']:>8.4f}{r['cv']:>8.4f}{r['acc']:>9.4f}{r['f1']:>8.4f}{r['tr_f1'] - r['cv']:>7.3f}")
    for n, r in results.items():
        print(f"  {n}: {fit_verdict(r['tr_f1'], r['cv'])}  | params={r['params']}")
    print_scoreboard(results, winner, len(y_test))
    print(f"\nWinner (by CV macro-F1 on train): {winner}")
    for n, r in results.items():
        print(f"\nConfusion matrix - {n}  (rows=true, cols=pred; order: {CATEGORIES})")
        print(r["cm"])
    print(f"\nGate on test set: {gate_summary['errors_flagged_for_review']}/{gate_summary['test_errors']} errors "
          f"flagged for review, {gate_summary['correct_but_flagged']} correct tickets also flagged.")
    print("\n=== MISCLASSIFIED EXAMPLES ===")
    for k, e in enumerate(examples, 1):
        print(f"\n[{k}] ({e['model']}, {e['kind']})\n  text     : {e['text']}\n"
              f"  true     : {e['true_label']}\n  predicted: {e['predicted_label']} (conf {e['confidence']})\n"
              f"  gate     : manual_review={e['manual_review']}\n  why      : {e['explanation']}")
    print(f"\nSaved: {MODEL_PATH}\nSaved: {REPORTS / 'metrics.json'}, confusion_matrix.png, system_architecture.png")
    prev = read_history()
    readiness(results, winner, stab_mean, stab_std, prev)
    append_history(results, winner)
    print(f"Run logged to {HISTORY_PATH.name} ({len(prev) // 2 + 1} run(s) so far).")


if __name__ == "__main__":
    main()
