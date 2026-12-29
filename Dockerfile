FROM python:3.12-slim

WORKDIR /app

# Install system fonts for Pillow & libass Reel typography + non-root HF user
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user && mkdir -p /app/data/media && chown -R user:user /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    FEEDPILOT_DRY_RUN=true \
    FEEDPILOT_EMBED_API=true \
    API_BASE_URL=http://127.0.0.1:8000 \
    CREWAI_DISABLE_TELEMETRY=true \
    OTEL_SDK_DISABLED=true \
    LITELLM_LOCAL_MODEL_COST_MAP=True

EXPOSE 7860

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
