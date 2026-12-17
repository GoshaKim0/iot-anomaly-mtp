# One image for all Python services; docker-compose picks the command.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY iot_anomaly ./iot_anomaly
RUN useradd --create-home app && mkdir -p /app/models /app/data /app/reports && chown -R app /app
USER app
