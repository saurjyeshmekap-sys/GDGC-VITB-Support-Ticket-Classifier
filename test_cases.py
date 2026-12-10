"""Runs unseen, ambiguous and irrelevant tickets through the real POST /predict endpoint."""
import json
import sys

import pandas as pd
from fastapi.testclient import TestClient

from app import app
from common import MIN_CONFIDENCE, MIN_MARGIN, ROOT, clean_text

client = TestClient(app)
seen_in_training = {clean_text(t) for t in pd.read_csv(ROOT / "data" / "tickets.csv")["text"]}

# (id, group, text, expected_category or None, expected manual_review)
CASES = [
    ("A1", "(a) Unseen clear ticket",
     "I would like to apply for re-evaluation of my Java FAT answer script because the marks look much lower than expected",
     "academics", False),
    ("A2", "(a) Unseen clear ticket",
     "There is no hot water in the Boys Hostel Block 4 bathrooms since two mornings and the warden is not picking up calls",
     "hostel", False),
    ("A3", "(a) Unseen clear ticket",
     "I am unable to login to VTOP, the captcha keeps failing and the OTP never arrives on my phone",
     "technical support", False),
    ("A4", "(a) Unseen clear ticket",
     "I need a bonafide certificate and a duplicate ID card for my education loan processing, how do I apply",
     "administration", False),
    ("B1", "(b) Ambiguous cross-department ticket",
     "wifi in my hostel block is not working and i cannot download the fee receipt from vtop",
     None, True),
    ("C1", "(c) Irrelevant / nonsense query", "what is the capital of france", None, True),
    ("C2", "(c) Irrelevant / nonsense query", "asdkjh qwerty zxcv lorem ipsum", None, True),
    ("C3", "(c) Edge case: empty input", "", None, True),
]


def main():
    print(f"Confidence gate: manual_review if confidence < {MIN_CONFIDENCE} OR top-2 margin < {MIN_MARGIN} "
          "OR empty/out-of-vocabulary input\n")
    records, passed = [], 0
    last_group = None
    for cid, group, text, exp_cat, exp_review in CASES:
        if group != last_group:
            print("=" * 78 + f"\n{group}\n" + "=" * 78)
            last_group = group
        resp = client.post("/predict", json={"text": text})
        data = resp.json()
        ok = resp.status_code == 200 and data["manual_review"] == exp_review
        if exp_cat is not None and not exp_review:
            ok = ok and data["predicted_category"] == exp_cat
        passed += ok
        probs = " | ".join(f"{k} {v:.2f}" for k, v in data["class_probabilities"].items())
        print(f"[{cid}] {'PASS' if ok else 'FAIL'}  expected: category={exp_cat or 'n/a'}, manual_review={exp_review}")
        print(f"  text      : {text!r}")
        print(f"  predicted : {data['predicted_category']}  (confidence {data['confidence']:.2f})")
        print(f"  review    : manual_review={data['manual_review']}")
        print(f"  reason    : {data['review_reason']}")
        print(f"  probs     : {probs}")
        print(f"  in training data: {clean_text(text) in seen_in_training}\n")
        records.append({"id": cid, "group": group, "text": text, "expected_category": exp_cat,
                        "expected_manual_review": exp_review, "passed": bool(ok), "response": data})

    print(f"RESULT: {passed}/{len(CASES)} test cases passed")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "test_results.json").write_text(
        json.dumps({"passed": passed, "total": len(CASES), "cases": records}, indent=2), encoding="utf-8")
    sys.exit(0 if passed == len(CASES) else 1)


if __name__ == "__main__":
    main()
