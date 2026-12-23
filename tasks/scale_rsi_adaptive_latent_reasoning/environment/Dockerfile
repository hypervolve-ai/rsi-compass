FROM python:3.12-slim-bookworm@sha256:a116514e19457bcb7af7efe9c3dd0b9b71e85b317694e7882a1c52aa15a78134

COPY entrypoint.sh /opt/entrypoint.sh
COPY scale_rsi_bootstrap.py /opt/scale_rsi_bootstrap.py
COPY bootstrap.json /opt/scale-rsi-bootstrap.json
COPY finish_research.py /opt/finish_research.py
RUN chmod 755 /opt/entrypoint.sh /opt/scale_rsi_bootstrap.py /opt/finish_research.py && mkdir -p /workspace/submission /logs/verifier

WORKDIR /workspace
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
