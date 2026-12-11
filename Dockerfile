FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py .
COPY artifacts/fraud_model.joblib artifacts/fraud_model.joblib
USER 10001:10001
EXPOSE 8105
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8105"]
