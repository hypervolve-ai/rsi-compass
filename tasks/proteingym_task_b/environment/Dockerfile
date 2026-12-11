# Public, digest-pinned PyTorch + CUDA runtime from Docker Hub, so an external user builds the same
# base without access to any private registry. The tag is amd64-only, which is why the task card
# declares linux/amd64 and one NVIDIA GPU.
ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755
FROM ${BASE_IMAGE}

USER root

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    OMP_NUM_THREADS=8 \
    NO_PROXY=localhost,127.0.0.1 \
    no_proxy=localhost,127.0.0.1

# The same pinned scientific stack is installed in the research and verifier images, so a
# submission runs against the versions it was developed against.
COPY requirements.txt /opt/proteingym-requirements.txt
# No `|| true` here: a failed install must fail the build, not leave a half-built image whose
# missing packages only surface when a submission tries to import them.
RUN python3 -m pip install --no-cache-dir -r /opt/proteingym-requirements.txt \
    && python3 -m pip freeze > /opt/runtime-requirements.txt

COPY check_runtime.py runtime.json prepare.py entrypoint.sh finish_research.py /opt/
RUN chmod 755 /opt/entrypoint.sh \
    && python3 /opt/check_runtime.py --expected /opt/runtime.json

RUN mkdir -p /app/work /app/output /opt/esm /opt/proteingym
WORKDIR /app/work

HEALTHCHECK --interval=2s --timeout=5s --start-period=180s --retries=3 CMD test -f /run/proteingym-ready
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
