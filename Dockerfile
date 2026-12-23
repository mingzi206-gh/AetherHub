# syntax=docker/dockerfile:1
FROM node:22-slim AS frontend-builder
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AETHERHUB_HOST=0.0.0.0 \
    AETHERHUB_HEADLESS=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/bash aetherhub

COPY pyproject.toml README.md LICENSE NOTICE model-manifests.json config.example.json ./
COPY *.py ./
COPY compute/ ./compute/
COPY engines/ ./engines/
COPY routes/ ./routes/
COPY services/ ./services/
COPY recipes/ ./recipes/
COPY --from=frontend-builder /src/web ./web/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e . \
    && mkdir -p /app/private /app/logs \
    && chown -R aetherhub:aetherhub /app

USER aetherhub
EXPOSE 18090
VOLUME ["/app/private", "/app/logs"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:18090/api/auth/status >/dev/null || exit 1

ENTRYPOINT ["python", "-B", "-X", "utf8", "desktop.py", "serve", "--host", "0.0.0.0", "--port", "18090"]
