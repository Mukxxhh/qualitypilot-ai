FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY dashboard ./dashboard
RUN pip install --upgrade pip && pip install ".[dashboard]"
RUN mkdir -p /app/uploads /var/lib/qualitypilot
EXPOSE 8000 8501
CMD ["uvicorn", "qualitypilot.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
