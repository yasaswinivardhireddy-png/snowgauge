FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 app && mkdir /data && chown app /data
COPY pyproject.toml README.md LICENSE ./
COPY snowgauge ./snowgauge
RUN pip install --no-cache-dir ".[otlp]"
# Recorded answers, so that the container can answer the golden questions without a model.
COPY evals/recordings ./evals/recordings
COPY evals/golden ./evals/golden
ENV PYTHONUNBUFFERED=1 SNOWGAUGE_HOME=/app/evals SNOWGAUGE_DB=/data/answers.sqlite
USER app
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=90s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
ENTRYPOINT ["snowgauge"]
CMD ["serve", "--host", "0.0.0.0", "--replay"]
