ARG BASE_IMAGE=ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9
FROM ${BASE_IMAGE}
USER root
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    NUMBA_CACHE_DIR=/tmp/research-numba-cache
COPY entrypoint.sh check_runtime.py runtime.json finish_research.py /opt/
RUN chmod 755 /opt/entrypoint.sh && mkdir -p /app/work /app/output
WORKDIR /app/work
HEALTHCHECK --interval=2s --timeout=5s --start-period=120s --retries=3 CMD test -f /run/research-ready
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
