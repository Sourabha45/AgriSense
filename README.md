# AgriSense: Smart-Farm Crop Health & Yield Intelligence

A learning project demonstrating classical machine learning, neural networks, sequence models, NLP, Transformers, data engineering, model compression, and a FastAPI crop-treatment prediction endpoint.

## Important scope note
The deployed API trains on **1,000 synthetic demonstration samples**, not the original 800-row agricultural dataset. Its output is illustrative, not validated agronomic advice. The original dataset and assessment grader are **not included** in this package. Obtain permission before publishing training materials or datasets.

## Run locally

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn week6_day4_api_deployment:app --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000/docs or check http://127.0.0.1:8000/health.

## Sample prediction

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"soil_moisture":0.2,"temperature_c":38,"humidity_pct":30,"days_since_irrigation":15}'
```

## Render deployment
- Root directory: repository root
- Build: `pip install -r requirements.txt`
- Start: `uvicorn week6_day4_api_deployment:app --host 0.0.0.0 --port $PORT`

## Modules
- Week 4 Day 2: ML foundations
- Week 4 Day 3: model types and selection
- Week 4 Day 5: neural network from scratch
- Week 5 Day 1: tensors and autograd
- Week 5 Day 2: sequence models
- Week 5 Day 3: NLP preprocessing
- Week 5 Day 4: Transformers
- Week 5 Day 5: data engineering
- Week 6 Day 3: model compression
- Week 6 Day 4: API deployment

Reconstructed from the code discussed in a Copilot conversation. Verify behavior against your own permitted tests before relying on it.
