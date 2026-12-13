FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY bankmate ./bankmate
RUN pip install --no-cache-dir .

COPY scripts ./scripts
COPY data ./data
COPY eval ./eval

RUN useradd --create-home bankmate
USER bankmate

EXPOSE 8000
CMD ["uvicorn", "bankmate.api:app", "--host", "0.0.0.0", "--port", "8000"]
