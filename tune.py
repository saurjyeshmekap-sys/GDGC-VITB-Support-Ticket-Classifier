"""Fine-tuning + over/underfitting diagnostics.

Selection uses ONLY the training split (5-fold stratified CV, return_train_score=True).
The held-out test set is touched once, at the very end, purely for reporting.

Usage:   python tune.py            full grid
         python tune.py --quick    smaller grid
         python tune.py --no-save  do not write reports/best_params.json
Then:    python train.py           (uses tuned params)   |   python train.py --no-tuned  (defaults)
"""
import argparse
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve

from train import (ALTERNATIVE, BASELINE, DEFAULT_PARAMS, GAP_LIMIT, PARAMS_PATH, REPORTS, SEED,
                   build_pipeline, explain_fit, fit_verdict, load_split)

C_GRID = {BASELINE: [0.3, 1, 3, 10, 30, 100], ALTERNATIVE: [0.03, 0.1, 0.3, 1, 3, 10]}
QUICK_C = {BASELINE: [3, 10, 30], ALTERNATIVE: [0.3, 1, 3]}


def search(name, x, y, skf, quick):
    c_values = (QUICK_C if quick else C_GRID)[name]
    ngrams, min_dfs = ([2], [1]) if quick else ([1, 2], [1, 2])
    rows = []
    for use_char, ngram_max, min_df, c in itertools.product([False, True], ngrams, min_dfs, c_values):
        p = {"ngram_max": ngram_max, "min_df": min_df, "use_char": use_char, "C": c}
        cv = cross_validate(build_pipeline(name, p), x, y, cv=skf, scoring="f1_macro")
        full = build_pipeline(name, p).fit(x, y)   # same train score train.py reports (fit on all 320 rows)
        rows.append({"params": p, "train": float(f1_score(y, full.predict(x), average="macro")),
                     "cv": float(cv["test_score"].mean()), "cv_std": float(cv["test_score"].std())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    _, x_train, y_train, x_test, y_test, _ = load_split()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best = {}
    picked_stats = {}

    for name in (BASELINE, ALTERNATIVE):
        rows = search(name, x_train, y_train, skf, args.quick)
        # Anti-overfit rule: any config within 1 point of the best CV counts as equally good;
        # among those pick the smallest train-CV gap, then the stronger regularisation (smaller C).
        top_cv = max(r["cv"] for r in rows)
        near = [r for r in rows if r["cv"] >= top_cv - 0.01]
        near.sort(key=lambda r: (round(r["train"] - r["cv"], 3), r["params"]["C"]))
        pick = near[0]
        rows.sort(key=lambda r: (round(r["cv"], 4), -round(r["train"] - r["cv"], 3), -r["params"]["C"]), reverse=True)
        rows = [pick] + [r for r in rows if r is not pick]
        best[name] = pick["params"]
        picked_stats[name] = pick
        print(f"\n=== {name}: chosen config first, then top 4 of {len(rows)} configs (5-fold CV on TRAIN split only) ===")
        print(f"{'char':<6}{'ngram':<7}{'min_df':<8}{'C':<7}{'TrainF1':>8}{'CV F1':>8}{'+-std':>7}{'Gap':>7}")
        for r in rows[:5]:
            p = r["params"]
            print(f"{str(p['use_char']):<6}{p['ngram_max']:<7}{p['min_df']:<8}{p['C']:<7}{r['train']:>8.3f}"
                  f"{r['cv']:>8.3f}{r['cv_std']:>7.3f}{r['train'] - r['cv']:>7.3f}")

    # Learning curves (train vs CV score as training size grows) for the tuned models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, name in zip(axes, (BASELINE, ALTERNATIVE)):
        sizes, tr, va = learning_curve(build_pipeline(name, best[name]), x_train, y_train, cv=skf,
                                       scoring="f1_macro", train_sizes=np.linspace(0.2, 1.0, 5))
        print(f"\nLearning curve - {name}")
        for n_, a, b in zip(sizes, tr.mean(axis=1), va.mean(axis=1)):
            print(f"  n_train={n_:>4}  train F1={a:.3f}  CV F1={b:.3f}  gap={a - b:.3f}")
        ax.plot(sizes, tr.mean(axis=1), "o-", label="train F1", color="#4285F4")
        ax.plot(sizes, va.mean(axis=1), "o-", label="CV F1", color="#EA4335")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("training examples")
        ax.set_ylabel("macro F1")
        ax.set_ylim(0.5, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    REPORTS.mkdir(exist_ok=True)
    fig.savefig(REPORTS / "learning_curves.png", dpi=160)
    plt.close(fig)

    # Final report: defaults vs tuned (test set used ONLY for reporting, never for selection)
    print("\n=== DEFAULT vs TUNED  (test set shown for reporting only) ===")
    print(f"{'Model':<34}{'Setting':<9}{'TrainF1':>8}{'CV F1':>8}{'TestAcc':>9}{'TestF1':>8}  Verdict")
    for name in (BASELINE, ALTERNATIVE):
        for label, p in (("default", DEFAULT_PARAMS[name]), ("tuned", best[name])):
            pipe = build_pipeline(name, p).fit(x_train, y_train)
            tr_f1 = f1_score(y_train, pipe.predict(x_train), average="macro")
            cv = cross_validate(build_pipeline(name, p), x_train, y_train, cv=skf, scoring="f1_macro")["test_score"].mean()
            pred = pipe.predict(x_test)
            print(f"{name:<34}{label:<9}{tr_f1:>8.3f}{cv:>8.3f}{accuracy_score(y_test, pred):>9.3f}"
                  f"{f1_score(y_test, pred, average='macro'):>8.3f}  {fit_verdict(tr_f1, cv)}")
        print(f"  tuned params: {best[name]}")
        ps = picked_stats[name]
        print(f"  why: {explain_fit(ps['train'], ps['cv'])}")

    if not args.no_save:
        PARAMS_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
        print(f"\nSaved {PARAMS_PATH}. Now run: python train.py")
    print("Learning curves saved to reports/learning_curves.png")


if __name__ == "__main__":
    main()
