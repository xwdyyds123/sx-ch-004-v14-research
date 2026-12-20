FROM python:3.14.2-slim@sha256:1a3c6dbfd2173971abba880c3cc2ec4643690901f6ad6742d0827bae6cefc925
ENV PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app
COPY v1-requirements.txt .
RUN --mount=type=bind,target=/context \
    if [ -d /context/.deps/wheels ]; then export PIP_FIND_LINKS=/context/.deps/wheels PIP_NO_INDEX=1; fi && \
    python -m pip install --no-cache-dir --only-binary=:all: -r v1-requirements.txt
COPY src/ ./
CMD ["python","-B","-m","v14.reproduce"]
