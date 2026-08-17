FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/huggingface \
    TRANSFORMERS_CACHE=/runpod-volume/huggingface

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY handler.py ./

CMD ["python", "handler.py"]
