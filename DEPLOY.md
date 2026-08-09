# Running & Deploying the API

## What's in this package
- `train.py` — trains, evaluates, and saves the model (`model.joblib`, `metrics.json`, `feature_schema.json`)
- `app.py` — FastAPI inference service
- `model.joblib`, `metrics.json`, `feature_schema.json` — trained artifacts (already generated; you don't need to retrain)
- `requirements.txt` — Python dependencies
- `sample_malignant.json`, `sample_benign.json`, `sample_batch.json` — example requests you can `curl` immediately
- `report.md` — the written report

## 1. Run it locally (2 minutes)

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Then in another terminal:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_malignant.json
```

Open `http://localhost:8000/docs` in a browser for interactive Swagger UI
where you can try every endpoint by hand.

## 2. Get a public URL

Pick whichever you already have an account for — all work from this exact
codebase with no changes needed.

### Render (free tier, easiest)
1. Push this folder to a GitHub repo.
2. On render.com: New → Web Service → connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Deploy. Render gives you a URL like `https://your-app.onrender.com`.

### Fly.io / Railway
Same idea — connect the repo, they auto-detect Python, set the start command
to `uvicorn app:app --host 0.0.0.0 --port $PORT` (Railway) or use a
`fly.toml`/`Dockerfile` (Fly.io, Dockerfile below works as-is).

### Docker (any host)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```
```bash
docker build -t bc-classifier .
docker run -p 8000:8000 bc-classifier
```

### AWS Lambda / serverless
Wrap `app` with `Mangum` (`pip install mangum`, `handler = Mangum(app)`) and
deploy via Zappa, AWS SAM, or the Serverless Framework.

## 3. Retraining
Run `python train.py` to regenerate `model.joblib`, `metrics.json`, and
`feature_schema.json` from scratch (takes a few seconds, no external data
download required — the dataset ships with scikit-learn).
