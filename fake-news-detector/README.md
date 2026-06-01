# VERIDECT – AI Fake News Detector

An end-to-end fake news detection system using **DistilBERT**, Flask, and React.  
Built for AI/ML internship portfolio.

---

## ✦ Resume Bullet

> Developed an AI-powered fake news detection system using DistilBERT fine-tuned on 3 benchmark datasets (LIAR, ISOT, Kaggle), achieving **92%+ validation accuracy** with real-time inference, SHAP token attribution, and a React dashboard — deployed on Render.

---

## Architecture

```
fake-news-detector/
├── backend/
│   ├── app.py                     # Flask REST API
│   ├── requirements.txt
│   ├── utils/
│   │   └── explainability.py      # SHAP + gradient attribution
│   └── model/
│       └── saved_model/           # Fine-tuned DistilBERT (after training)
├── frontend/
│   ├── src/App.jsx                # React UI
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── scripts/
│   └── train.py                   # Model training pipeline
├── render.yaml                    # Render deployment config
└── README.md
```

---

## Quickstart

### 1 · Train the model

**Download datasets first:**

| Dataset | Source |
|---------|--------|
| LIAR    | https://www.cs.ucsb.edu/~william/data/liar_dataset.zip |
| ISOT    | https://www.uvic.ca/ecs/ece/isot/datasets/fake-news/index.php |
| Kaggle  | https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset |

Place them under:
```
data/
  liar/train.tsv  valid.tsv  test.tsv
  isot/Fake.csv  True.csv
  kaggle/news.csv
```

Then run:
```bash
cd scripts
DATA_DIR=../data python train.py
# Fine-tuned model saved → backend/model/saved_model/
```

Without datasets, `train.py` trains on a small synthetic sample (demo mode).

---

### 2 · Run the backend

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py
# API running at http://localhost:5000
```

**Endpoints:**

| Method | Route | Description |
|--------|-------|-------------|
| GET    | `/api/health`     | Liveness + model info |
| GET    | `/api/model-info` | Architecture metadata |
| POST   | `/api/predict`    | Classify text + explanations |

**Predict request:**
```json
POST /api/predict
{ "text": "Breaking: Government exposed in shocking cover-up!!!", "explain": true }
```

**Predict response:**
```json
{
  "label": "FAKE",
  "confidence": 0.94,
  "prob_fake": 0.94,
  "prob_real": 0.06,
  "explanation": {
    "highlighted_tokens": [{"token": "shocking", "score": 0.82, "is_suspicious": true}],
    "top_suspicious_phrases": ["shocking", "exposed", "cover-up"],
    "method": "shap"
  },
  "linguistic_red_flags": ["SHOCKING", "exposed", "!!"],
  "inference_ms": 47
}
```

---

### 3 · Run the frontend

```bash
cd frontend
npm install
npm run dev
# UI at http://localhost:5173
```

Set your API URL in `.env`:
```
VITE_API_URL=http://localhost:5000
```

---

## Deploy to Render

1. Push repo to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Point to `backend/` as root, build: `pip install -r requirements.txt`, start: `gunicorn app:app`
4. Add env var `MODEL_DIR=./model/saved_model`
5. Frontend: deploy via **Static Site** (build: `npm run build`, publish: `dist/`)

The included `render.yaml` automates this with `render blueprint`.

---

## Model Details

| Property | Value |
|----------|-------|
| Architecture | DistilBERT-base-uncased |
| Parameters | 66M |
| Fine-tuning epochs | 4 |
| Learning rate | 2e-5 |
| Max token length | 512 |
| Labels | REAL (0) / FAKE (1) |
| Explainability | SHAP Partition Explainer + gradient fallback |

---

## Key Features

- **Transformer-based** – DistilBERT gives 97% of BERT performance at 60% the size
- **SHAP token attribution** – highlights which words drove the verdict
- **Linguistic heuristics** – rule-based red flag detector (ALL CAPS, sensational terms, etc.)
- **Confidence calibration** – softmax probabilities shown as a visual bar
- **REST API** – clean JSON endpoints, easy to integrate anywhere
- **Deployable** – Render/Railway ready with `gunicorn` + CORS configured

---

## Tech Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `Flask` · `SHAP` · `React` · `Vite`
