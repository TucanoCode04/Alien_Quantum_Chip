# One image, runs anywhere (QCentroid, a cloud service, a VM, a laptop). How to deploy it: deploy/README.md.
# Build from the repo root:  docker build -f deploy/Dockerfile -t qhack .
# The build sees only the files .dockerignore lets through: never the real device file, the spec or the notebooks.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml ./
COPY deploy/constraints.txt ./deploy/
COPY src ./src
# The exact versions we tested, so a rebuild on Friday installs the same packages (to update: deploy/README.md).
RUN pip install --no-cache-dir -c deploy/constraints.txt .

# Only the DEV device files. The real device file holds the hidden answers: it is never in the image. It is mounted
# at deploy time and DEVICE_CONFIG points to it (deploy/README.md).
COPY device_configs/dev_device.yaml device_configs/physics_dev_device.yaml ./device_configs/
# The participants' Python client and its example (script and notebook), downloadable at /client/<name>
COPY client/qhack_client.py client/rabi_sweep.py client/rabi_sweep.ipynb ./client/
# The participant handout, downloadable at /client/participant_handout.md
COPY docs/participant_handout.md ./docs/

# Not root. The database lives on the /data volume, which this user owns.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin qhack \
    && mkdir /data && chown qhack /data
USER qhack

# FORWARDED_ALLOW_IPS: behind the HTTPS proxy of the hosting, trust its X-Forwarded-Proto, so that the few
# absolute URLs the server builds (redirects) say https. Nothing else uses the client's address.
# SIM_WORKERS: the simulations run in this many processes; set it to the server's number of CPU cores.
# OPENBLAS_NUM_THREADS=1: else NumPy starts a thread per core of the HOST for every matrix product, which made each
# simulation ~10x slower in a container limited to 2 CPUs (measured with deploy/load_test.py).
# MALLOC_ARENA_MAX=2: else the C library gives each of the server's ~50 threads a memory arena of its own, and the
# main process grew ~6 MB a minute under load, without stopping (1-hour test of 9 Dec, deploy/README.md); with
# 2 arenas, much less and slowing down, at the same speed.
ENV DEVICE_CONFIG=/app/device_configs/dev_device.yaml \
    CLIENT_DIR=/app/client \
    HANDOUT_PATH=/app/docs/participant_handout.md \
    DATABASE_URL=sqlite:////data/qhack.db \
    SIMULATOR=stub \
    SIM_WORKERS=2 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8000 \
    FORWARDED_ALLOW_IPS=*
VOLUME /data
EXPOSE 8000

# One uvicorn worker: the rate limits live in its memory (the simulations run in SIM_WORKERS processes of their own).
# --no-access-log: the app writes its own JSON access log (team, status, timing; never API keys). exec: uvicorn gets
# the stop signal and shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn qhack.platform.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-access-log"]
