# Use a lightweight Python image with uv pre-installed
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV HF_HOME=/app/.cache/huggingface

# Install production dependencies only
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra-index-url https://download.pytorch.org/whl/cpu

# Pre-download base NLI model and NLTK data into /app/.cache
RUN uv run --no-project python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; m='MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'; AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m, num_labels=3)"
RUN uv run --no-project python -m nltk.downloader -d /app/nltk_data punkt punkt_tab

# Final stage
FROM python:3.12-slim-bookworm

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/app/.cache/huggingface \
    NLTK_DATA=/app/nltk_data

# Copy installed dependencies, cached HF model, and NLTK data
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/.cache /app/.cache
COPY --from=builder /app/nltk_data /app/nltk_data

# Copy application code and promoted LoRA adapter
COPY app /app/app
COPY helpers /app/helpers
COPY models/current /app/models/current

EXPOSE 8000

CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]