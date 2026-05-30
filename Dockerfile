FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py data.py load_env.py tracking.py model1.py model2.py ./

ENV CLEARML_API_HOST=http://host.docker.internal:8008
ENV CLEARML_WEB_HOST=http://host.docker.internal:8080
ENV CLEARML_FILES_HOST=http://host.docker.internal:8081
ENV CLEARML_API_ACCESS_KEY=EGRTCO8JMSIGI6S39GTP43NFWXDQOW
ENV CLEARML_API_SECRET_KEY=LPEJbGJ6bK4tujQcmrD3i1dbMBDdwUwelVa-LG0K0FFmY9bzH_H0Sw

ENTRYPOINT ["python"]
