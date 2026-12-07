# Demo image (CPU). Build:  docker build -t nlp-project .
# Run:                      docker run -p 7860:7860 nlp-project   -> http://localhost:7860
# Trained models are copied from models/checkpoints/ at build time (train first, or mount:
#   docker run -p 7860:7860 -v "$PWD/models/checkpoints:/app/models/checkpoints" nlp-project)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/usr/share/nltk_data GRADIO_SERVER_NAME=0.0.0.0 PORT=7860
WORKDIR /app

# CPU-only PyTorch first (the default wheel bundles CUDA and is ~5x larger)
ARG TORCH_VERSION=2.15.0
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==${TORCH_VERSION}

COPY requirements.txt .
RUN grep -v '^torch==' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt \
 && python -m nltk.downloader -d /usr/share/nltk_data wordnet averaged_perceptron_tagger_eng

COPY . .
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860')" || exit 1
CMD ["python", "app.py"]
