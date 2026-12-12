# Hugging Face Space (Docker SDK) for the Streamlit review dashboard.
# This is a deliberately separate, minimal Dockerfile from the repo root's
# one (which builds the FastAPI backend for Render) -- HF's Docker SDK
# always looks for a Dockerfile at the Space's own repo root, and this
# folder is pushed to the Space as an isolated root via `git subtree
# push`, so the two never collide. See DEPLOY.md.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Docker Spaces proxy to port 7860 by default.
EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
