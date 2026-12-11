FROM python:3.11.9-slim-bookworm AS base
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-lock.txt

FROM base AS trainer
COPY api.py train.py model_artifact.py smoke_train.py ./
RUN python smoke_train.py --output /fixture-model

FROM base
LABEL org.opencontainers.image.description="Fraud scoring API with a model trained on a synthetic smoke fixture"
COPY api.py model_artifact.py ./
COPY --from=trainer /fixture-model/ ./artifacts/
USER 10001:10001
EXPOSE 8105
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8105"]
