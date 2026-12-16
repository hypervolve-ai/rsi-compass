ARG BASE_IMAGE=ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9
FROM ${BASE_IMAGE}
USER root
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false \
    HF_HOME=/app/work/.cache/huggingface XDG_CACHE_HOME=/app/work/.cache \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 NUM_GPUS=1 JEV_HOURS=3 JEV_RESEARCH_SECONDS=10800
COPY entrypoint.sh check_runtime.py runtime.json finish_research.py /opt/
COPY gpu_run.py /usr/local/bin/gpu-run
RUN chmod 755 /opt/entrypoint.sh /usr/local/bin/gpu-run && mkdir -p /app/work /app/output /opt/env
WORKDIR /app/work
HEALTHCHECK --interval=2s --timeout=5s --start-period=120s --retries=3 CMD test -f /run/jev-ready
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
