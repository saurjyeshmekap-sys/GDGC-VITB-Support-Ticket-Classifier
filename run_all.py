"""One command: runs the whole pipeline in order and prints a verification checklist.

    python run_all.py                 # full run
    python run_all.py --skip-tune     # reuse reports/best_params.json (faster)
    python run_all.py --skip-tests    # environments without FastAPI / httpx
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(title, script):
    print(f"\n{'=' * 78}\n{title}  ->  python {script}\n{'=' * 78}", flush=True)
    proc = subprocess.Popen([sys.executable, script], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    proc.wait()
    return proc.returncode, "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tune", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()

    plan = [("1. Generate dataset", "generate_data.py")]
    if not a.skip_tune:
        plan.append(("2. Tune hyper-parameters", "tune.py"))
    plan += [("3. Train and evaluate (run 1)", "train.py"),
             ("4. Train again (reproducibility check)", "train.py"),
             ("5. Check the confidence-gate thresholds", "tune_gate.py")]
    if not a.skip_tests:
        plan.append(("6. Test cases through /predict", "test_cases.py"))
    plan.append(("7. Build the Word documents", "build_docs.py"))

    results, outputs = [], {}
    for title, script in plan:
        code, out = step(title, script)
        results.append((title, code == 0))
        outputs[title] = out
        if code != 0 and script != "test_cases.py":
            print(f"\nStopped: {script} failed (exit code {code}).")
            break

    train2 = outputs.get("4. Train again (reproducibility check)", "")
    tests = outputs.get("6. Test cases through /predict", "")
    ready = "-> READY" in train2
    m = re.search(r"RESULT: (\d+)/(\d+)", tests)
    files = ["data/tickets.csv", "models/ticket_classifier.joblib", "reports/metrics.json", "reports/confusion_matrix.png",
             "reports/system_architecture.png", "docs/Project_Report.docx", "docs/Design_Workflow.docx"]

    print(f"\n{'=' * 78}\nVERIFICATION CHECKLIST\n{'=' * 78}")
    for title, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    for f in files:
        print(f"  [{'PASS' if (ROOT / f).exists() else 'FAIL'}] file exists: {f}")
    print(f"  [{'PASS' if ready else 'FAIL'}] train.py ready-to-submit check (fit, stability, reproducibility)")
    if a.skip_tests:
        print("  [SKIP] test cases (--skip-tests)")
    else:
        good = bool(m) and m.group(1) == m.group(2)
        print(f"  [{'PASS' if good else 'FAIL'}] test cases: {m.group(0) if m else 'no result found'}")
    video = ROOT / "demo_Saurjyesh_Mekap_25BAI10312.mp4"
    print(f"  [{'PASS' if video.exists() else 'INFO'}] demo video present (made separately by process_demo_video.py)")
    print("\nNext: python app.py  ->  open http://127.0.0.1:8000")
    sys.exit(0 if all(ok for _, ok in results) and ready else 1)


if __name__ == "__main__":
    main()
