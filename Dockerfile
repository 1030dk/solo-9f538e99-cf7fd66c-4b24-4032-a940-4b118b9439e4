FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Run as an unprivileged account: unpacking must not depend on root.
RUN groupadd --system --gid 10001 unpacker \
    && useradd --system --uid 10001 --gid unpacker --home-dir /srv \
       --no-create-home --shell /usr/sbin/nologin unpacker

WORKDIR /srv

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Scratch space for per-request work and the sample image.  Creating it here
# gives the named volume used by docker compose the right ownership.
RUN install -d -o unpacker -g unpacker -m 0700 /srv/work

USER 10001:10001

ENV HOME=/tmp \
    TMPDIR=/tmp

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
