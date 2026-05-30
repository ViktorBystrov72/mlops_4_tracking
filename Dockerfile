FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py data.py load_env.py tracking.py model1.py model2.py ./

ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000

ENTRYPOINT ["python"]
