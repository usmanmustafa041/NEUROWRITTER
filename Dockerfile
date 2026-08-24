FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NEUROWRITER_DATA_DIR=/var/lib/neurowriter

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY neurowriter ./neurowriter
COPY models ./models

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /var/lib/neurowriter/eeg /var/lib/neurowriter/reports \
    && chown -R appuser:appuser /app /var/lib/neurowriter

USER appuser
EXPOSE 8000

CMD ["uvicorn", "neurowriter.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
