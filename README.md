<p align="center">
  <img src="assets/gdgc_logo.png" alt="Google Developer Groups on Campus, VIT Bhopal University" width="380">
</p>

<h1 align="center">Student Support Ticket Classifier</h1>
<p align="center"><b>Artificial Intelligence and Machine Learning Team</b> &middot; Task Round 2026&ndash;27<br>
Google Developer Groups on Campus (GDGC) &mdash; VIT Bhopal University</p>

| | |
|---|---|
| **Candidate** | Saurjyesh Mekap |
| **Registration number** | 25BAI10312 |
| **Task** | Route student support requests to the right department and flag uncertain ones for manual review |
| **Stack** | Python, scikit-learn, FastAPI, Pydantic, python-docx (CPU only, no external API) |

## What it does

A student types a short complaint or question. The system predicts one of four departments (**academics**, **hostel**,
**technical support**, **administration**), returns a confidence score and the probability of every class, and sets
`manual_review: true` when the request is ambiguous, low-confidence, empty or unrelated to student support.

## Results (reference run)

600 synthetic tickets (150 per class), stratified 80/20 split with `random_state=42`: 480 train, 120 test.

| Model | Train F-1 | CV F-1 | Test accuracy | Test macro F-1 | Train-CV gap | Verdict |
|---|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression** (selected) | 97.7% | 93.8% | **95.8%** | **95.8%** | 4.0% | Good fit |
| TF-IDF + Calibrated LinearSVC | 96.0% | 93.5% | 95.0% | 95.0% | 2.5% | Good fit |

- The winner is chosen by 5-fold cross-validation on the training split, never by the test set.
- Repeated 5x3 cross-validation of the winner: 93.8% &plusmn; 2.4%.
- 5 of 120 test tickets are wrong, and all five are mixed-intent tickets (for example a hostel washroom complaint plus a lab software request).
  They are explained in `reports/metrics.json` and in `docs/Project_Report.docx`.
- The confidence gate flagged 3 of the 5 errors and 8 correct tickets (11 of 120 sent to a human).
- Numbers can differ by a fraction of a point with another scikit-learn version. `python run_all.py` reprints all of them.

## System architecture

```
 TRAINING PIPELINE (run once)
 +------------------+   +----------------+   +--------------------+   +------------------+   +------------------+   +--------------------------+
 | generate_data.py |-->| clean_text()   |-->| stratified 80/20   |-->| TF-IDF           |-->| LogReg vs        |-->| models/                  |
 | data/tickets.csv |   | lowercase,     |   | split              |   | fitted on        |   | Calibrated       |   | ticket_classifier.joblib |
 | 600 tickets      |   | strip punct.   |   | random_state=42    |   | X_train only     |   | LinearSVC        |   | (pipeline + vocabulary)  |
 +------------------+   +----------------+   +--------------------+   +------------------+   | 5-fold CV picks  |   +------------+-------------+
                                                                                              | the winner       |                |
                                                                                              +------------------+                | loaded once
 SERVING PIPELINE (per request)                                                                                                   v
 +-----------------+   +-----------------+   +------------------+   +--------------------+   +--------------------------+   +--------------------+
 | Browser UI /    |-->| FastAPI         |-->| Pydantic         |-->| predict_proba()    |-->| CONFIDENCE GATE          |-->| Pydantic           |
 | JSON client     |   | POST /predict   |   | TicketRequest    |   | on the loaded      |   | conf < 0.4  OR           |   | PredictionResponse |
 |                 |   |                 |   | (validates text) |   | pipeline           |   | margin < 0.2  OR         |   | -> UI / JSON       |
 +-----------------+   +-----------------+   +------------------+   +--------------------+   | empty / out-of-vocab     |   +--------------------+
                                                                                              +--------------------------+
```

A higher-resolution version is in `reports/system_architecture.png`.

## The confidence gate (dual threshold)

A prediction is routed to a human if **any** of these rules fires:

| Rule | Condition | Catches |
|---|---|---|
| 1. Low confidence | top probability `< 0.40` | flat probability distributions |
| 2. Small margin | top-1 probability minus top-2 probability `< 0.20` | two-way ties between departments |
| 3. Out of vocabulary | fewer than 30% of the content words are known to the model, or the text is empty | nonsense and unrelated questions |

```python
manual_review = (
    top1 < 0.40
    or (top1 - top2) < 0.20
    or empty_input
    or vocabulary_coverage < 0.30
)
```

The thresholds for rules 1 and 2 were chosen by `tune_gate.py` from out-of-fold predictions on the **training** split,
balancing errors caught against review workload. The test set was not used. The first values tried (0.55 and 0.15) sent
about 47% of tickets to review, which is too many. Known limit: a confidently wrong prediction passes the gate.

## Setup and run

Python 3.10 or newer.

```bash
pip install -r requirements.txt

python run_all.py            # whole pipeline + checklist (about 2 minutes)
python app.py                # start the website, then open http://127.0.0.1:8000
```

Or step by step:

```bash
python generate_data.py      # data/tickets.csv
python tune.py               # reports/best_params.json, learning curves
python train.py              # models/ticket_classifier.joblib, metrics, confusion matrix, architecture diagram
python tune_gate.py          # confirms the gate thresholds
python test_cases.py         # 8 test cases through the real /predict endpoint
python build_docs.py         # docs/Project_Report.docx and docs/Design_Workflow.docx
```

If Python warns about a scikit-learn version when loading the model, run `python train.py` (about 15 seconds) to rebuild it.

**Google Colab:** upload the project zip, then

```bash
!unzip -q -o GDGC_VITB_AIML_25BAI10312_Complete_Project.zip
%cd GDGC_VITB_AIML_25BAI10312
!pip install -q -r requirements.txt
!python run_all.py
```

## API

`POST /predict` with a JSON body:

```json
{ "text": "Hostel Block 2 Wi-Fi keeps failing during my online quiz" }
```

Response (`200 OK`):

```json
{
  "predicted_category": "technical support",
  "confidence": 0.3786,
  "class_probabilities": {
    "academics": 0.1611,
    "administration": 0.0997,
    "hostel": 0.3606,
    "technical support": 0.3786
  },
  "manual_review": true,
  "review_reason": "low confidence: top probability 0.38 < 0.4; ambiguous: top-2 margin 0.02 < 0.2 (technical support vs hostel)"
}
```

| Field | Type | Meaning |
|---|---|---|
| `text` (request) | string, up to 1000 characters, may be empty | the student's message |
| `predicted_category` | string | one of the four departments, or `uncertain` for empty / out-of-vocabulary input |
| `confidence` | float 0 to 1 | probability of the predicted class |
| `class_probabilities` | object | probability of every class |
| `manual_review` | boolean | `true` when any gate rule fired |
| `review_reason` | string | which rule fired, or why the ticket passed |

`GET /` serves the web interface. `GET /health` returns the model name and class list.

## What every file does

| File | Plain-English job |
|---|---|
| `generate_data.py` | Writes the 600 synthetic tickets (seed 42): realistic VIT Bhopal wording, informal shorthand, and about 14% mixed-intent tickets so the score is not fake-perfect. |
| `common.py` | Shared brain: text cleaning, the gate thresholds, the model loader and `predict_ticket()`, which the app and the tests both call. |
| `tune.py` | Tries many settings with cross-validation on the training split, prints default versus tuned scores and learning curves, and saves the best settings. |
| `train.py` | Splits the data, trains both models, evaluates on the test set, prints the scoreboard with plain-language fit reasons, explains the wrong predictions, saves the model, metrics and diagrams. |
| `tune_gate.py` | Sweeps the two gate thresholds on out-of-fold data and recommends values. |
| `app.py` | FastAPI service with Pydantic validation, the JSON endpoint and the single-page web interface. |
| `test_cases.py` | Sends 4 unseen clear tickets, 1 ambiguous ticket, 2 irrelevant queries and 1 empty input to `/predict` and checks the results. |
| `build_docs.py` | Builds the two Word documents from the real result files, with the page watermark. |
| `process_demo_video.py` | Adds the title card, name bar and male voiceover to the raw screen recording. |
| `run_all.py` | Runs everything in order and prints a PASS/FAIL checklist. |
| `requirements.txt` | Python packages. |

Folders: `data/` (dataset), `models/` (saved model), `reports/` (metrics, confusion matrix, architecture diagram, tuning results),
`docs/` (Word documents), `assets/` (logo, page background), `demo/` (raw screen recording).

## How the pieces connect

`generate_data.py` writes the CSV. `train.py` and `tune.py` read it, and `train.py` saves one `.joblib` bundle containing the winning pipeline,
its class list and its vocabulary. `app.py` loads that bundle once and calls `common.predict_ticket()` for each request, so the gate
logic exists in exactly one place. `test_cases.py` calls the running app, and `build_docs.py` reads `reports/metrics.json`
and the figures that `train.py` produced.

## Demo video

`demo_Saurjyesh_Mekap_25BAI10312.mp4` (about 3 minutes): opening title card, a name bar across the top, captions, and (once
`process_demo_video.py` has been run with internet access) a male neural voiceover. It walks through the architecture, the version history,
training and evaluation, the live web interface with a clear ticket, an ambiguous ticket and an irrelevant query, and the automated tests.
It is an AI-generated demonstration assembled from the real outputs of this project, not a live screen capture.

```bash
python process_demo_video.py                         # needs ffmpeg; voice needs: pip install edge-tts
python process_demo_video.py --voice en-IN-PrabhatNeural
```

## Limitations

- The dataset is synthetic and template-based, so scores describe this distribution and not real student messages.
- Mixed-intent tickets cap achievable accuracy in the mid-90s, and a confidently wrong prediction passes the gate.
- Future work: collect anonymised real tickets, route mixed tickets to two departments, and compare a small pretrained sentence encoder.

## Acknowledgements

- Libraries: scikit-learn, pandas, NumPy, joblib, matplotlib, FastAPI, Uvicorn, Pydantic, httpx, python-docx, Pillow, edge-tts, ffmpeg.
- No pretrained model and no external language-model API is used. Both classifiers are trained from scratch on the generated data.
- The GDG on Campus logo comes from the task brief.
- An AI assistant (Claude by Anthropic) helped write and review code and documentation. The candidate ran the pipeline and can explain and demonstrate every component.

&mdash; Saurjyesh Mekap &middot; 25BAI10312 &middot; GDGC VIT Bhopal, Artificial Intelligence and Machine Learning Team
