FROM python:3.7.17-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/ecosort/taco_detector
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git libglib2.0-0 libsm6 libxext6 libxrender1 && rm -rf /var/lib/apt/lists/*
COPY requirements-legacy.txt .
RUN pip install --no-cache-dir 'pip<24.1' && pip install --no-cache-dir -r requirements-legacy.txt
COPY . .
ENTRYPOINT ["python", "detector.py"]
EXPOSE 8001
