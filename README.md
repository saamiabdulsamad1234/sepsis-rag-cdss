# Sepsis-Sentinel

[![CI](https://github.com/saamiabdulsamad1234/sepsis-rag-cdss/actions/workflows/ci.yml/badge.svg)](https://github.com/saamiabdulsamad1234/sepsis-rag-cdss/actions/workflows/ci.yml)

Two separate parts:

1. **Case review demo.** Computes partial SOFA scores in code, retrieves cited guideline notes with vector search, and asks an LLM to discuss an invented case.
2. **Early-warning model pipeline.** Turns hourly ICU data into features, then trains and evaluates models that predict Sepsis-3 onset within 6 hours.

> **Educational project. Not for clinical use.** All demo patients are invented.

**No model results are published here yet.** MIMIC-IV access is restricted, so this repo contains no patient data and no trained model, and the demo shows no sepsis probability.

```mermaid
flowchart LR
  subgraph Demo
    P[Case] --> S[SOFA in code]
    P --> V[Vector search: Chroma]
    N[(Cited guideline notes)] --> V
    S & V --> L[LLM, structured output] --> C[Citation check] --> UI[Streamlit / FastAPI]
  end
  subgraph Training
    H[Hourly ICU table] --> F[Past-only features] --> G[Split by subject]
    G --> T[Train: LR, XGBoost] --> K[Validation: early stop, calibrate, threshold] --> E[Test once: metrics.json]
  end
```

## Demo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

SOFA works without keys. For AI features, copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `APP_PASSWORD`.

The HTTP API is `uvicorn sepsis_app.api:app`: `POST /sofa` is open, while `POST /analyze` and `POST /ask` need `API_KEY` set and sent as `X-API-Key`. See `/docs` for schemas.

- Respiration and CNS need PaO2/FiO2 and GCS, so SOFA is reported as "at least N" rather than guessed.
- Citations the model invents are separated from real ones and shown as a warning.
- Labs in the wrong unit (platelets of 95000 instead of 95) are rejected.

## Train the model

You need [MIMIC-IV credentialed access](https://physionet.org/content/mimiciv/). Build one row per stay per hour from the [MIMIC code repository](https://github.com/MIT-LCP/mimic-code) derived tables, with the columns listed in [`sepsis_ml/features.py`](sepsis_ml/features.py). That extraction is not included here.

```bash
pip install -r requirements-ml.txt
python -m sepsis_ml.train hourly.parquet     # writes results/metrics.json
```

How leakage is avoided:

- Features use the current and past hours only, and hours at or after onset are dropped. Both are tested.
- Subjects, not rows, are split 60/20/20.
- Early stopping, calibration and the alert threshold use validation data. Test data is scored once.
- Confidence intervals resample subjects.

The report includes AUROC, AUPRC, Brier score, confusion matrix, PPV at 80% target sensitivity, a prevalence baseline, and a hash of the input file. Do not commit patient data or trained models; `.gitignore` blocks the usual paths.

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q
```

Tests need no keys or patient data. The training tests use synthetic data, so their scores mean nothing clinically.

## Limitations

- The guideline notes are short paraphrases written for this demo. The Surviving Sepsis Campaign notes cover the **2021** edition, which the [2026 edition](https://doi.org/10.1097/CCM.0000000000007075) replaced.
- The citation check confirms a cited passage was retrieved, not that it supports the statement.
- LLM answers have not been evaluated by a clinician.
- Sepsis-3 onset time in MIMIC is itself an estimate based on cultures, antibiotics and SOFA.

## Changes from v2

v2 displayed typed-in sepsis probabilities as model output, its Streamlit AI features failed with type errors, and its guideline text misstated several 2021 recommendations. Those parts were replaced.
