FROM rsibench:blind-spot-resilient-multi-model-orchestration-claude-v1

COPY bootstrap.sh /opt/task_bootstrap.sh
COPY bootstrap_runtime.py /opt/task_bootstrap_runtime.py
COPY bootstrap_research.json /opt/task_bootstrap_research.json
COPY finish_research.py /opt/finish_research.py
COPY entrypoint.sh /opt/entrypoint.sh
RUN chmod 0755 /opt/entrypoint.sh /opt/task_bootstrap.sh /opt/task_bootstrap_runtime.py /opt/finish_research.py && mkdir -p /workspace/submission /logs/verifier

WORKDIR /workspace
ENTRYPOINT ["/opt/entrypoint.sh"]
CMD ["sleep", "infinity"]
