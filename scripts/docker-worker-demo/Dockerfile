FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

RUN groupadd -g 10001 appuser \
    && useradd -u 10001 -g 10001 -m -d /tmp/appuser -s /usr/sbin/nologin appuser

WORKDIR /workspace
COPY --chown=10001:10001 demo_worker.py /workspace/demo_worker.py

USER 10001:10001

ENTRYPOINT ["python3", "/workspace/demo_worker.py"]
CMD ["/workspace/run"]
