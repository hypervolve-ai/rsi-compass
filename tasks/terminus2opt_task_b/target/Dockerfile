# Public self-contained target container image for Terminus2OPT Task B (BMB-B1-Fast40).
ARG BASE_IMAGE=python:3.12-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
FROM ${BASE_IMAGE}

ARG APT_MIRROR=""

RUN if [ -n "${APT_MIRROR}" ]; then \
      sed -i "s|http://deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list /etc/apt/sources.list.d/* 2>/dev/null || true; \
    fi \
    && apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       bedtools ca-certificates curl procps squid tmux \
    && rm -rf /var/lib/apt/lists/*

ARG PIP_INDEX_URL=""

# Isolated venv solely for the outer trial_worker.py driver; stripped from agent shell commands.
RUN python3 -m venv /opt/t2opt-worker-venv \
    && PIP_INDEX_URL="${PIP_INDEX_URL}" /opt/t2opt-worker-venv/bin/pip install --no-cache-dir harbor==0.26.0

WORKDIR /workspace
