# Sandbox image for proposals: CPU-only, pinned packages, no tabular foundation models (PLAN §6.2).
# Build:  docker build -t bottomless-sandbox:dev harness/
# The resulting image digest is recorded in every run's meta.json.
FROM python:3.12-slim
# LightGBM's Linux wheel needs the OpenMP runtime, which the slim image lacks (C2 replay, 2026-10-03).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /usr/local/bin/uv
COPY sandbox-requirements.txt /tmp/sandbox-requirements.txt
# Compile bytecode at build time: the read-only root filesystem means a container can never cache it, and
# recompiling scikit-learn or LightGBM on every start doubled container start-up under 3 workers
# (results/timing/timing-20261004-sbx3-* vs -bytecode3-*; approved by the researcher on 2026-10-04).
RUN uv pip install --system --no-cache --compile-bytecode -r /tmp/sandbox-requirements.txt \
    && rm /tmp/sandbox-requirements.txt /usr/local/bin/uv
COPY entry.py /harness/entry.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "/harness/entry.py"]
