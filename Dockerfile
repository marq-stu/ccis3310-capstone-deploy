# Inference image for the capstone transaction classifier (SageMaker bring-your-own container).
# Python must match the minor version Colab trained with (Part 2 prints it). Change 3.12 if not.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_DIR=/opt/ml/model

WORKDIR /opt/program
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ /opt/program/

EXPOSE 8080
# Exec form, so SageMaker's stop signals reach the process (SageMaker container contract).
ENTRYPOINT ["python", "/opt/program/entry.py"]
