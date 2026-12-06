# Base image pinned by digest (Python 3.11.18) so rebuilds start from identical bytes.
FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# LightGBM's wheel links against the system OpenMP runtime, which the slim image omits.
# Do not pin libgomp1's Debian patch version: mirrors drop old revisions and break
# rebuilds. Reproducibility comes from the digest-pinned base image and hash-locked pip.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so this layer is cached until the lock file changes.
# The lock lists the full transitive closure with hashes; wheels only, no sdist builds.
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps --only-binary :all: -r requirements.lock

COPY src/ ./src/
COPY data/sample/ ./data/sample/
ENV PYTHONPATH=/app/src

# Writable processed output for the non-root demo run.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/data/processed/sample \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "-m", "yubi_valuation"]
CMD ["run", "--data", "data/sample", "--out", "data/processed/sample"]
