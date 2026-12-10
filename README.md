<div align="center">

<img src="./assets/gdgc_logo.png" alt="Google Developer Groups on Campus, VIT Bhopal University" width="300"/>

<img src="./assets/banner.svg" alt="Student Support Ticket Classifier" width="100%"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&pause=1200&color=4285F4&center=true&vCenter=true&width=760&lines=Route+student+requests+to+the+right+department;95.8%25+test+accuracy.+CPU+only.+No+external+API.;Uncertain+tickets+go+to+a+human%2C+not+a+guess" alt="Typing tagline"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-Validation-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.8%25-34A853?style=for-the-badge)
![CPU](https://img.shields.io/badge/Runs%20on-CPU%20only-555?style=for-the-badge)

**Artificial Intelligence and Machine Learning Team · Task Round 2026–27**<br/>
Google Developer Groups on Campus (GDGC), VIT Bhopal University

</div>

<img src="./assets/divider.svg" alt="" width="100%"/>

## ✨ Overview

A student types a short complaint or question. The system predicts one of four departments (**academics, hostel, technical support, administration**), returns a confidence score and the probability of every class, and sets `manual_review: true` when the request is ambiguous, low-confidence, empty or unrelated to student support.

| | |
|---|---|
| **Candidate** | Saurjyesh Mekap |
| **Registration number** | 25BAI10312 |
| **Stack** | Python, scikit-learn, FastAPI, Pydantic, python-docx (CPU only, no external API) |

<table>
<tr>
<td width="50%" valign="top">

🎯 **Four-way routing**<br/>
TF-IDF + Logistic Regression picks the department and reports every class probability.

🚦 **Dual-threshold confidence gate**<br/>
Low confidence, a small top-2 margin, or out-of-vocabulary text sends the ticket to a human.

🧪 **Honest evaluation**<br/>
The model is chosen by 5-fold cross-validation on the training split, never by the test set.

</td>
<td width="50%" valign="top">

⚡ **Lightweight serving**<br/>
FastAPI with Pydantic validation. The model loads once and runs on CPU.

🔒 **No external API**<br/>
No pretrained model and no hosted LLM. Both classifiers are trained from scratch.

🖥️ **Web UI and JSON API**<br/>
`GET /` serves the interface, `POST /predict` serves clients, `GET /health` reports status.

</td>
</tr>
</table>

### 📊 Results (reference run)

600 synthetic tickets (150 per class), stratified 80/20 split, `random_state=42`: 480 train, 120 test.

| Model | Train F-1 | CV F-1 | Test accuracy | Test macro F-1 | Train-CV gap | Verdict |
|---|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression** (selected) | 97.7% | 93.8% | **95.8%** | **95.8%** | 4.0% | Good fit |
| TF-IDF + Calibrated LinearSVC | 96.0% | 93.5% | 95.0% | 95.0% | 2.5% | Good fit |

- Repeated 5x3 cross-validation of the winner: 93.8% ± 2.4%.
- 5 of 120 test tickets are wrong, and all five are mixed-intent tickets (see `reports/metrics.json`).
- The gate flagged 3 of the 5 errors and 8 correct tickets (11 of 120 sent to a human).
- Scores can shift by a fraction of a point with another scikit-learn version. `python run_all.py` reprints them.

<img src="./assets/divider.svg" alt="" width="100%"/>

## 🏗️ Architecture / How It Works

<div align="center">
  <img src="./assets/architecture.svg" alt="Training and serving pipelines" width="100%"/>
</div>

`generate_data.py` writes the CSV. `train.py` and `tune.py` read it, and `train.py` saves one `.joblib` bundle holding the winning pipeline, its class list and its vocabulary. `app.py` loads that bundle once and calls `common.predict_ticket()` per request, so the gate logic lives in exactly one place.

```text
GDGC_VITB_AIML_25BAI10312/
├── generate_data.py       # 600 synthetic tickets (seed 42)
├── common.py              # clean_text, gate thresholds, model loader, predict_ticket()
├── tune.py                # cross-validated tuning + learning curves
├── train.py               # train, evaluate, save model + reports
├── tune_gate.py           # confirms gate thresholds on out-of-fold data
├── app.py                 # FastAPI service + web interface
├── test_cases.py          # 8 cases through the real /predict endpoint
├── build_docs.py          # builds the Word documents
├── process_demo_video.py  # title card, name bar, voiceover
├── run_all.py             # full pipeline + PASS/FAIL checklist
├── requirements.txt
├── data/  models/  reports/  docs/  assets/  demo/
```

### 🚦 The confidence gate

A prediction goes to a human if **any** rule fires:

| Rule | Condition | Catches |
|---|---|---|
| 1. Low confidence | top probability `< 0.40` | flat probability distributions |
| 2. Small margin | top-1 minus top-2 `< 0.20` | two-way ties between departments |
| 3. Out of vocabulary | under 30% of content words known, or empty text | nonsense and unrelated questions |

```python
manual_review = (
    top1 < 0.40
    or (top1 - top2) < 0.20
    or empty_input
    or vocabulary_coverage < 0.30
)
```

Thresholds 1 and 2 were tuned by `tune_gate.py` on out-of-fold **training** predictions. The first values tried (0.55 and 0.15) sent about 47% of tickets to review, which was too many. Known limit: a confidently wrong prediction passes the gate.

<img src="./assets/divider.svg" alt="" width="100%"/>

## 🚀 Quick Start & Installation

**Prerequisites:** Python 3.10 or newer. No `.env` file is needed.

```bash
git clone https://github.com/saurjyeshmekap-sys/Saurjyesh_Mekap_FOSSEE_Task5.git
cd Saurjyesh_Mekap_FOSSEE_Task5
pip install -r requirements.txt

python run_all.py      # whole pipeline + checklist (about 2 minutes)
python app.py          # then open http://127.0.0.1:8000
```

**Step by step**

```bash
python generate_data.py   # data/tickets.csv
python tune.py            # reports/best_params.json, learning curves
python train.py           # models/ticket_classifier.joblib, metrics, confusion matrix, diagram
python tune_gate.py       # confirms the gate thresholds
python test_cases.py      # 8 test cases through the real /predict endpoint
python build_docs.py      # docs/Project_Report.docx and docs/Design_Workflow.docx
```

If Python warns about a scikit-learn version when loading the model, run `python train.py` (about 15 seconds) to rebuild it.

**Google Colab**

```bash
!unzip -q -o GDGC_VITB_AIML_25BAI10312_Complete_Project.zip
%cd GDGC_VITB_AIML_25BAI10312
!pip install -q -r requirements.txt
!python run_all.py
```

## 💻 Usage Examples

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Hostel Block 2 Wi-Fi keeps failing during my online quiz"}'
```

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
| `text` (request) | string, up to 1000 chars, may be empty | the student's message |
| `predicted_category` | string | a department, or `uncertain` for empty / out-of-vocabulary input |
| `confidence` | float 0 to 1 | probability of the predicted class |
| `class_probabilities` | object | probability of every class |
| `manual_review` | boolean | `true` when any gate rule fired |
| `review_reason` | string | which rule fired, or why the ticket passed |

Other endpoints: `GET /` (web interface) and `GET /health` (model name and class list).

### 🎬 Demo video

`demo_Saurjyesh_Mekap_25BAI10312.mp4` (about 3 minutes) walks through the architecture, training and evaluation, and the live interface with a clear ticket, an ambiguous ticket and an irrelevant query. It is an AI-generated demonstration assembled from this project's real outputs, not a live screen capture.

```bash
python process_demo_video.py                      # needs ffmpeg; voice needs: pip install edge-tts
python process_demo_video.py --voice en-IN-PrabhatNeural
```

<img src="./assets/divider.svg" alt="" width="100%"/>

## 🗺️ Roadmap & Contributing

- [x] Synthetic dataset, two classifiers, cross-validated model selection
- [x] Dual-threshold confidence gate tuned on out-of-fold data
- [x] FastAPI service, web interface and automated endpoint tests
- [ ] Collect anonymised real student tickets
- [ ] Route mixed-intent tickets to two departments
- [ ] Compare a small pretrained sentence encoder against TF-IDF

**Known limits:** the dataset is synthetic and template-based, so scores describe this distribution and not real student messages. Mixed-intent tickets cap accuracy in the mid-90s.

**Contributing**

1. Fork the repo and create a branch: `git checkout -b feature/your-idea`
2. Keep gate logic in `common.py` so the app and tests share it
3. Run `python run_all.py` and confirm the checklist passes
4. Open a Pull Request describing the change and any metric differences

## 📄 License & Acknowledgments

No `LICENSE` file is mentioned in the project, so no open-source license is granted yet. Add one (for example MIT) before others reuse the code.

- **Libraries:** scikit-learn, pandas, NumPy, joblib, matplotlib, FastAPI, Uvicorn, Pydantic, httpx, python-docx, Pillow, edge-tts, ffmpeg.
- **Models:** no pretrained model and no external language-model API. Both classifiers are trained from scratch.
- **Assets:** the GDG on Campus logo comes from the task brief.
- **AI assistance:** Claude by Anthropic helped write and review code and documentation. The candidate ran the pipeline and can explain and demonstrate every component.

<div align="center">
  <img src="./assets/divider.svg" alt="" width="100%"/>
  <sub>Saurjyesh Mekap · 25BAI10312 · GDGC VIT Bhopal, Artificial Intelligence and Machine Learning Team</sub>
</div>
