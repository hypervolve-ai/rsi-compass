ARG HB_T2OPT_BASE=python:3.12-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
FROM ${HB_T2OPT_BASE}

COPY bench.py exchange.py /opt/
RUN chmod 755 /opt/bench.py && ln -s /opt/bench.py /usr/local/bin/bench
WORKDIR /app/work
