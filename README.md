# NeuroWriter

Component-based EEG diagnostic support prototype derived from the supplied SRS. The XAI component uses **LIME**, not SHAP.

## Components

`Web/API -> authentication + upload -> EDF preprocessing -> CNN boundary -> LIME explainer -> PDF report -> SQLite/files`

Each stage is isolated under `neurowriter/components` and communicates through typed domain objects. The repository includes a lightweight 1D CNN trained on reproducible synthetic EEG-like feature data. It verifies real training, persisted weights, inference, and LIME integration, but is not clinically valid.

`NEUROWRITER_MODEL_PATH` selects the active artifact. The real-data pilot is `models/chbmit_cnn.npz`; it can also point to another `.npz` artifact with the same architecture or a trained Keras model. Set a strong `NEUROWRITER_SESSION_SECRET` for shared deployments.

Retrain the demonstration model with `python scripts/train_synthetic_cnn.py`. Metrics and provenance are written beside the weights.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn neurowriter.main:app --reload
```

Open http://127.0.0.1:8000 and sign in with `admin` / `admin123`. Change the password/secret before any shared deployment.

## Docker and Nginx

The Docker deployment runs the FastAPI analysis service and Nginx as separate containers. Nginx is the only public service and proxies requests to the application. EEG uploads, SQLite metadata, and generated reports are retained in the `neurowriter_data` Docker volume.

```powershell
docker compose up --build -d
```

Open http://127.0.0.1:8080. Check status with `docker compose ps` and stop the deployment with `docker compose down`. To retain data, do not add `-v` to the stop command.

For a shared/production deployment, copy `.env.example` to `.env`, set `NEUROWRITER_ENV=production`, provide a 32+ character `NEUROWRITER_SESSION_SECRET`, and replace the default admin password. Put HTTPS/TLS in front of Nginx before enabling production mode; production cookies are HTTPS-only.

For production, set `NEUROWRITER_ENV=production`, a random `NEUROWRITER_SESSION_SECRET` of at least 32 characters, and non-default `NEUROWRITER_ADMIN_USERNAME` / `NEUROWRITER_ADMIN_PASSWORD`. Startup fails safely if production uses insecure defaults, and cookies are marked HTTPS-only.

## Vercel deployment

`api/index.py` provides the serverless entry point. Vercel uses temporary `/tmp` storage, so accounts, uploads, SQLite metadata and generated reports are not durable across cold starts. The hosted build is a demonstration deployment; persistent production hosting requires an external database and object storage.

## LIME design

The preprocessor converts EDF channels into filtered, normalized 10-second windows. The model boundary derives channel-level RMS, line-length, and peak-amplitude features. LIME perturbs these features locally and reports signed contributions, relevant channels, and the most influential time windows. This keeps explainability model-agnostic and independently replaceable.

## Tests

```powershell
pytest
```

## Clinical limitation

NeuroWriter is decision-support software. It does not provide a diagnosis, prove causality, recommend treatment, or replace review of the original EEG by a qualified professional.
