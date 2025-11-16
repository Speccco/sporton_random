# Project API gateway + model services

This scaffold provides a single gateway API that routes requests to multiple model services. It includes:

- `gateway/` - Flask app that exposes `/api/<model_name>/predict` and proxies to model services.
- `model1/`, `model2/`, `model3/` - simple Flask model services that return dummy predictions. Place your real model files next to each service (e.g. `model1.pkl`, `model2.h5`, `model3.pt`).
- `docker-compose.yml` - builds and runs all services together.

Ports exposed by default:

- Gateway: http://localhost:8000
- Model1: http://localhost:5001
- Model2: http://localhost:5002
- Model3: http://localhost:5003

Quick start (PowerShell on Windows):

```powershell
# from the workspace root (where this README sits)
cd .\project
docker compose up --build
```

Smoke tests (after services are up):

```powershell
# Gateway index
Invoke-RestMethod -Method GET -Uri http://localhost:8000/

# Predict via gateway -> model1
Invoke-RestMethod -Method POST -Uri http://localhost:8000/api/model1/predict -Body '{"text":"hello"}' -ContentType 'application/json'
```

Notes:

- The model services currently return dummy predictions. To use a real model, add the model file (see file names above) and update the corresponding `requirements.txt` and `app.py` to load the model (e.g., add `tensorflow` or `torch` if required).
- If you want only two model services instead of three, remove the unused `model3/` folder and delete the `model3` service in `docker-compose.yml`.
