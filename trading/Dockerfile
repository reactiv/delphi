FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1

RUN pip install --no-cache-dir uv

WORKDIR /app

# Install server dependencies
COPY requirements.txt /app/
RUN uv pip install --system -r requirements.txt

# Install the trading package
COPY pyproject.toml /app/
COPY src /app/src
RUN uv pip install --system --no-deps .

CMD ["uvicorn", "trading.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
