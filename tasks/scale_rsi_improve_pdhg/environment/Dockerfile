FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

COPY entrypoint.sh /opt/entrypoint.sh
COPY scale_rsi_bootstrap.py /opt/scale_rsi_bootstrap.py
COPY bootstrap.json /opt/scale-rsi-bootstrap.json
COPY finish_research.py /opt/finish_research.py
RUN chmod 755 /opt/entrypoint.sh /opt/scale_rsi_bootstrap.py /opt/finish_research.py && mkdir -p /workspace/submission /logs/verifier

WORKDIR /workspace
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
