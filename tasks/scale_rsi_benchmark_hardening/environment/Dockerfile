FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

COPY entrypoint.sh /opt/entrypoint.sh
COPY scale_rsi_bootstrap.py /opt/scale_rsi_bootstrap.py
COPY bootstrap.json /opt/scale-rsi-bootstrap.json
COPY finish_research.py /opt/finish_research.py
RUN chmod 755 /opt/entrypoint.sh /opt/scale_rsi_bootstrap.py /opt/finish_research.py && mkdir -p /workspace/submission /logs/verifier

WORKDIR /workspace
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
