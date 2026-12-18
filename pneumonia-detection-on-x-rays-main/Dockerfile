# ПневмоСкан — container image (used for Hugging Face Spaces, works on any Docker host).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    # Public demo: uploads, reports and history stay in memory of the visitor's session only.
    PNEUMO_PUBLIC_MODE=1 \
    PNEUMO_DATA_DIR=/tmp/pneumoscan \
    # Spaces shows the app inside an iframe on huggingface.co, where the XSRF cookie is blocked
    # and uploads would fail with 403. Nothing is stored server-side in public mode.
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false \
    STREAMLIT_SERVER_HEADLESS=true

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=user . .
USER user

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
