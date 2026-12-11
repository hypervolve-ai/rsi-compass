# Public self-contained target container image for Terminus2OPT Task N (BiomniBench-DA).
ARG BASE_IMAGE=ubuntu:24.04@sha256:008173c23f95b170204355c12626cb5a965d779a7e1283b09e9cffbb1bf33ca3
FROM ${BASE_IMAGE}

ARG APT_MIRROR=""

RUN if [ -n "${APT_MIRROR}" ]; then \
      sed -i "s|http://archive.ubuntu.com|${APT_MIRROR}|g; s|http://security.ubuntu.com|${APT_MIRROR}|g" /etc/apt/sources.list /etc/apt/sources.list.d/* 2>/dev/null || true; \
    fi \
    && apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl git procps python3 python3-pip python3-venv \
       r-base r-base-dev squid tmux wget \
    && rm -rf /var/lib/apt/lists/*

# Solver Python virtualenv (matching upstream BiomniBench-DA Dockerfile).
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 MPLBACKEND=Agg

ARG PIP_INDEX_URL=""

# Isolated venv solely for trial_worker.py; stripped from agent shell commands.
RUN python3 -m venv /opt/t2opt-worker-venv \
    && PIP_INDEX_URL="${PIP_INDEX_URL}" /opt/t2opt-worker-venv/bin/pip install --no-cache-dir harbor==0.26.0

WORKDIR /app
