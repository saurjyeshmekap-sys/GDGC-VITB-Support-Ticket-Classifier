"""Pick the confidence-gate thresholds WITHOUT touching the test set.

Method: 5-fold out-of-fold probabilities on the TRAIN split (each ticket is scored by a model that never saw it),
then sweep MIN_CONFIDENCE and MIN_MARGIN. For each pair we report how many wrong predictions the gate catches
and how many correct tickets it needlessly sends to a human (review load). The test set is used once, at the end,
only to report the chosen pair.

Usage: python tune_gate.py   (after python train.py)
"""
import itertools

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common import MIN_CONFIDENCE, MIN_MARGIN, load_bundle
from train import SEED, build_pipeline, load_params, load_split

MAX_REVIEW_LOAD = 0.20     # at most 20% of tickets may go to a human


def gate_stats(proba, y, classes, min_conf, min_margin):
    order = np.sort(proba, axis=1)
    top1, top2 = order[:, -1], order[:, -2]
    pred = np.array([classes[i] for i in proba.argmax(axis=1)])
    wrong = pred != y
    flag = (top1 < min_conf) | ((top1 - top2) < min_margin)
    return dict(errors=int(wrong.sum()), caught=int((wrong & flag).sum()), review=float(flag.mean()),
                false_alarm=int((~wrong & flag).sum()), n=len(y))


def main():
    bundle = load_bundle()
    winner = bundle["model_name"]
    params = load_params()[winner]
    _, x_train, y_train, x_test, y_test, _ = load_split()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pipe = build_pipeline(winner, params)
    oof = cross_val_predict(pipe, x_train, y_train, cv=skf, method="predict_proba")
    classes = sorted(set(y_train))

    rows = []
    for c, m in itertools.product(np.arange(0.40, 0.76, 0.05), np.arange(0.05, 0.41, 0.05)):
        s = gate_stats(oof, y_train, classes, c, m)
        rows.append((round(float(c), 2), round(float(m), 2), s))
    ok = [r for r in rows if r[2]["review"] <= MAX_REVIEW_LOAD]
    best = max(ok, key=lambda r: (r[2]["caught"] / max(r[2]["errors"], 1), -r[2]["review"]))

    print(f"Winner: {winner}\nOut-of-fold errors on train: {rows[0][2]['errors']} of {rows[0][2]['n']}\n")
    print(f"{'min_conf':>8}{'min_margin':>11}{'errors caught':>15}{'review load':>13}{'false alarms':>14}")
    cur = gate_stats(oof, y_train, classes, MIN_CONFIDENCE, MIN_MARGIN)
    print(f"{MIN_CONFIDENCE:>8}{MIN_MARGIN:>11}{cur['caught']:>9}/{cur['errors']:<5}{cur['review']:>12.1%}"
          f"{cur['false_alarm']:>14}   <- current setting")
    for c, m, s in sorted(ok, key=lambda r: (-r[2]["caught"], r[2]["review"]))[:6]:
        tag = "   <- chosen" if (c, m) == (best[0], best[1]) else ""
        print(f"{c:>8}{m:>11}{s['caught']:>9}/{s['errors']:<5}{s['review']:>12.1%}{s['false_alarm']:>14}{tag}")

    probs_test = bundle["pipeline"].predict_proba(x_test)
    t_cur = gate_stats(probs_test, y_test, classes, MIN_CONFIDENCE, MIN_MARGIN)
    t_new = gate_stats(probs_test, y_test, classes, best[0], best[1])
    print(f"\nTEST (reporting only)  current: caught {t_cur['caught']}/{t_cur['errors']}, review load {t_cur['review']:.1%}"
          f"\n                       chosen : caught {t_new['caught']}/{t_new['errors']}, review load {t_new['review']:.1%}")
    print(f"\nTo apply, set in common.py:  MIN_CONFIDENCE = {best[0]}   MIN_MARGIN = {best[1]}")


if __name__ == "__main__":
    main()
