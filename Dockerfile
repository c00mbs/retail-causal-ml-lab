FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY config.example.json ./
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home lab && chown -R lab /app
USER lab
HEALTHCHECK --interval=30s --timeout=5s \
  CMD python -m retail_causal_ml_lab.cli summary > /dev/null || exit 1
CMD ["python", "-m", "retail_causal_ml_lab.cli", "eval"]
