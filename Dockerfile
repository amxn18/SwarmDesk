FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/swarmdesk/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /srv

# PyTorch's CPU runtime needs libgomp; certificates are used for provider APIs
# and downloading the public embedding model on first startup.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN groupadd --system --gid 10001 swarmdesk \
    && useradd --system --uid 10001 --gid swarmdesk --create-home \
       --home-dir /home/swarmdesk --shell /usr/sbin/nologin swarmdesk \
    && mkdir -p /home/swarmdesk/.cache/huggingface \
    && chown -R swarmdesk:swarmdesk /home/swarmdesk

# app.db reads the seed data from /srv/data and NeMo loads its rails from /srv/rails.
COPY --chown=10001:10001 app ./app
COPY --chown=10001:10001 data ./data
COPY --chown=10001:10001 rails ./rails

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3); assert json.load(response).get('ok') is True"]

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
