# Reuse the validated PostTrainBench runtime, including its CUDA/ML dependencies.
# Pin the user-selected tag so later registry updates cannot change this runtime.
ARG BASE_IMAGE=ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9
FROM ${BASE_IMAGE}

USER root

ENV HF_HOME=/opt/hf-cache \
    XDG_CACHE_HOME=/opt/cache \
    VLLM_API_KEY=inspectai \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    NUM_GPUS=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    NO_PROXY=localhost,127.0.0.1 \
    no_proxy=localhost,127.0.0.1

# Verify the measured dependencies and Inspect implementation, without upgrades.
COPY runtime.json check_runtime.py /opt/
RUN python3 /opt/check_runtime.py --expected /opt/runtime.json \
    && python3 -m pip freeze > /opt/runtime-requirements.txt

# Harbor selects and installs the research agent at runtime, independently of
# the historical "claude" base-image tag.
COPY prepare.py shared_assets.json entrypoint.sh finish_research.py /opt/
RUN chmod 755 /opt/entrypoint.sh \
    && mkdir -p /opt/models \
    && ln -s /hypervolve/share/data-refactor/models/Qwen3-1.7B-Base /opt/models/Qwen3-1.7B-Base
# The selected Harbor agent installs its own CLI during research setup.
RUN mkdir -p /app/work /app/output
WORKDIR /app/work
HEALTHCHECK --interval=2s --timeout=5s --start-period=120s --retries=3 CMD test -f /run/math500-ready
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
