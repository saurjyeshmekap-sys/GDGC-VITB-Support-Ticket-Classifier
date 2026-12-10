"""Shared text cleaning, model bundle helpers and the dual-threshold confidence gate."""
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ticket_classifier.joblib"
CATEGORIES = ["academics", "hostel", "technical support", "administration"]

# Confidence gate (documented in README): manual review if ANY rule fires.
MIN_CONFIDENCE = 0.40        # rule 1: top-1 probability must be >= 0.40 (chosen by tune_gate.py)
MIN_MARGIN = 0.20            # rule 2: top-1 minus top-2 probability must be >= 0.20 (chosen by tune_gate.py)
MIN_VOCAB_COVERAGE = 0.30    # rule 3: >= 30% of content words must be known to the model


def clean_text(text):
    """Lowercase, unify Wi-Fi / re-evaluation spellings, strip punctuation, collapse spaces."""
    text = str(text).lower()
    text = re.sub(r"wi[\s-]?fi", "wifi", text)
    text = re.sub(r"re[\s-]?evaluation", "reevaluation", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_bundle(pipeline, model_name):
    tfidf = pipeline.named_steps["tfidf"]
    if hasattr(tfidf, "transformer_list"):      # word + char FeatureUnion: word vectorizer is first
        tfidf = tfidf.transformer_list[0][1]
    vocab = tfidf.vocabulary_
    return {
        "pipeline": pipeline,
        "model_name": model_name,
        "classes": [str(c) for c in pipeline.classes_],
        "unigrams": frozenset(t for t in vocab if " " not in t),
    }


def load_bundle(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python train.py` first.")
    return joblib.load(path)


def predict_ticket(text, bundle):
    """Classify one ticket and apply the confidence gate. Returns a plain dict."""
    cleaned = clean_text(text)
    classes = bundle["classes"]
    tokens = cleaned.split()
    content = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    known = [t for t in content if t in bundle["unigrams"]]
    coverage = len(known) / len(content) if content else 0.0

    reasons = []
    oov = False
    if not content:
        oov = True
        reasons.append("empty input or no meaningful words")
    elif coverage < MIN_VOCAB_COVERAGE:
        oov = True
        reasons.append(
            f"out-of-vocabulary input: only {coverage:.0%} of content words are known "
            f"(minimum {MIN_VOCAB_COVERAGE:.0%})"
        )

    if tokens:
        probs = bundle["pipeline"].predict_proba([cleaned])[0]
    else:
        probs = np.full(len(classes), 1.0 / len(classes))

    order = np.argsort(probs)[::-1]
    top1, top2 = float(probs[order[0]]), float(probs[order[1]])
    if top1 < MIN_CONFIDENCE:
        reasons.append(f"low confidence: top probability {top1:.2f} < {MIN_CONFIDENCE}")
    if top1 - top2 < MIN_MARGIN:
        reasons.append(
            f"ambiguous: top-2 margin {top1 - top2:.2f} < {MIN_MARGIN} "
            f"({classes[order[0]]} vs {classes[order[1]]})"
        )

    manual = bool(reasons)
    return {
        "predicted_category": "uncertain" if oov else classes[order[0]],
        "confidence": round(top1, 4),
        "class_probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "manual_review": manual,
        "review_reason": "; ".join(reasons) if manual else (
            f"passed all checks (confidence {top1:.2f}, margin {top1 - top2:.2f}, "
            f"vocabulary coverage {coverage:.0%})"
        ),
    }
