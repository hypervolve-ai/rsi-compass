FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97

COPY entrypoint.sh /opt/entrypoint.sh
COPY scale_rsi_bootstrap.py /opt/scale_rsi_bootstrap.py
COPY bootstrap.json /opt/scale-rsi-bootstrap.json
COPY finish_research.py /opt/finish_research.py
RUN chmod 755 /opt/entrypoint.sh /opt/scale_rsi_bootstrap.py /opt/finish_research.py && mkdir -p /workspace/submission /logs/verifier

WORKDIR /workspace
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
