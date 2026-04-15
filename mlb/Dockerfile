FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1

RUN pip install --no-cache-dir uv

WORKDIR /app

# Install only server dependencies (skip torch, catboost, whr, etc.)
COPY requirements-server.txt /app/
RUN uv pip install --system -r requirements-server.txt

# Install the mlb package itself (editable not needed — volume mount in compose)
COPY pyproject.toml /app/
COPY src /app/src
RUN uv pip install --system --no-deps .

CMD ["uvicorn", "mlb.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
