ARG BASE_IMAGE=ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9
FROM ${BASE_IMAGE}
USER root
# Install browser and NLTK system dependencies before research starts.
ARG APT_MIRROR=http://archive.ubuntu.com/ubuntu
RUN rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources \
    && printf 'deb %s noble main universe\ndeb %s noble-updates main universe\ndeb %s noble-security main universe\n' \
        "$APT_MIRROR" "$APT_MIRROR" "$APT_MIRROR" > /etc/apt/sources.list \
    && apt-get update -qq \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libdrm2 libxkbcommon0 \
       libatspi2.0-0t64 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 \
       libcairo2 libasound2t64 libx11-6 libxcb1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/task-tree/assets/infer/envs/ms-playwright \
    XDG_CACHE_HOME=/tmp/cua-cache
COPY entrypoint.sh check_runtime.py runtime.json finish_research.py prepare_machine_docker.sh /opt/
RUN chmod 755 /opt/entrypoint.sh && mkdir -p /app/work /app/output
WORKDIR /app/work
HEALTHCHECK --interval=2s --timeout=5s --start-period=120s --retries=3 CMD test -f /run/cua-ready
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
