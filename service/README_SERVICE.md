# CairoGo Risk & Decision Service (Part 3)

## Files at Submission Root Used by Service
- `predict.py`, `prep.py`, `model.joblib`
- `policy.py`, `DECISION_RULES.json`, `customer_history.csv`

## Endpoints
- `GET /health` -> `{"status": "ok"}`
- `POST /predict` -> accepts `{"records": [...]}` (columns of `holdout_inputs.csv`), returns `{"predictions": [{"trip_id", "p_fail"}]}`
- `POST /decide` -> accepts `{"records": [...]}` (columns of `holdout_inputs.csv`), returns `{"decisions": [{"trip_id", "action", "p_fail", "est_loss", "est_benefit"}], "summary": {...}}`

## Run Locally
```bash
uvicorn service.app:app --host 127.0.0.1 --port 8000
python service/test_request.py http://127.0.0.1:8000 CairoGo_pack_v00/holdout_inputs.csv
```

## Build & Run with Docker (from submission root)
```bash
docker build -f service/Dockerfile -t cairogo-team .
docker run --rm -p 8000:8000 cairogo-team
python service/test_request.py http://127.0.0.1:8000 CairoGo_pack_v00/holdout_inputs.csv
```
