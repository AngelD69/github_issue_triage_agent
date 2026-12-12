# FastAPI webhook backend, for Render (or any Docker host).
# The Streamlit dashboard deploys separately to Hugging Face Spaces (see
# DEPLOY.md and the HF Space frontmatter at the top of README.md) -- it
# only needs streamlit+requests, so it doesn't need this heavier image.
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml ./
COPY src ./src
RUN uv pip install --system --no-cache .

COPY . .
RUN chmod +x scripts/start_api.sh

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# Render (and most Docker hosts) inject $PORT; default to 8000 for local `docker run`.
ENV PORT=8000
CMD ["scripts/start_api.sh"]
