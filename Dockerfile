FROM python:3.12-slim

LABEL org.opencontainers.image.title="FishHarness" \
      org.opencontainers.image.description="DeepSeek-V4.1 native single-brain social agent harness for OneBot v11" \
      org.opencontainers.image.source="https://github.com/bianwuqiong/fish-harness" \
      org.opencontainers.image.licenses="LicenseRef-MITNC-1.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FISH_HARNESS_CONFIG=/app/config.toml

WORKDIR /app

# Install package dependencies first for better Docker layer caching
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY fish_harness ./fish_harness

RUN pip install --no-cache-dir . \
    && mkdir -p /app/data

EXPOSE 18002
VOLUME ["/app/data"]

ENTRYPOINT ["fish-harness"]
CMD ["run", "--config", "/app/config.toml", "--host", "0.0.0.0", "--port", "18002", "--shadow"]
