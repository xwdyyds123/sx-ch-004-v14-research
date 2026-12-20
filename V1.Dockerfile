FROM python:3.14.2-slim@sha256:1a3c6dbfd2173971abba880c3cc2ec4643690901f6ad6742d0827bae6cefc925
ENV PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /research
COPY v1-requirements.txt .
RUN --mount=type=bind,target=/context \
    if [ -d /context/.deps/wheels ]; then export PIP_FIND_LINKS=/context/.deps/wheels PIP_NO_INDEX=1; fi && \
    python -m pip install --no-cache-dir --only-binary=:all: -r v1-requirements.txt
COPY *.py strategy-selections.json bstar-monthly.csv stress-results.csv null-results.csv V1-protocol.md ./
COPY v1/ v1/
CMD ["python","-B","run_v1.py","--full"]
