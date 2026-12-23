FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

COPY entrypoint.sh /opt/entrypoint.sh
COPY scale_rsi_bootstrap.py /opt/scale_rsi_bootstrap.py
COPY bootstrap.json /opt/scale-rsi-bootstrap.json
COPY finish_research.py /opt/finish_research.py
RUN chmod 755 /opt/entrypoint.sh /opt/scale_rsi_bootstrap.py /opt/finish_research.py && mkdir -p /workspace/submission /logs/verifier

WORKDIR /workspace
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
