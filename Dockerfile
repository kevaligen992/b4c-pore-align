FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY docs ./docs

EXPOSE 8080

CMD ["python3", "-m", "b4c_pore_align", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/tmp/b4c_pore_state.sqlite3"]
