FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --locked

COPY predict.py ./
COPY model/ ./model/

EXPOSE 9696

CMD ["/app/.venv/bin/uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
