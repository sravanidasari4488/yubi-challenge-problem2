# Streamlit desk image (sample data only). Separate from the CLI `make run` image.
FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    PYTHONPATH=/app/src

WORKDIR /app

# libgomp1 unpinned: Debian patch versions churn on mirrors; see README.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock ./
RUN pip install --require-hashes --no-deps --only-binary :all: -r requirements.lock

COPY src/ ./src/
COPY data/sample/ ./data/sample/
COPY .streamlit/ ./.streamlit/
COPY scripts/streamlit_entrypoint.sh ./scripts/streamlit_entrypoint.sh
RUN chmod +x /app/scripts/streamlit_entrypoint.sh \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/data/processed/sample_app \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501
ENTRYPOINT ["/app/scripts/streamlit_entrypoint.sh"]
