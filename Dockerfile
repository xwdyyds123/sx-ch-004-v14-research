# SX-CH-004 candidate strategy: reproducible research environment.
# The image contains the code and dependencies; market data must be supplied
# by the reviewer via the documented public sources (no data is bundled).
FROM python:3.14-slim

ENV PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

# One-command review: creates runs/a-v14-five-* under /app/runs.
# Mount a writable runs/ volume to retain outputs.
CMD ["python", "-B", "-m", "v14.review_five"]
