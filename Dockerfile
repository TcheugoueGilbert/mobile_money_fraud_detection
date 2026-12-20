FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY configs ./configs
COPY src ./src
COPY models ./models
COPY reports/metrics.json reports/dashboard.html ./reports/
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
# One worker on purpose: the recipient-state engine lives in process memory (see docs: scaling).
CMD ["uvicorn", "momofraud.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
