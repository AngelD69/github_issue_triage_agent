# Minimal Dockerfile for the Streamlit review dashboard. Used as a Render
# web service (render.yaml's "triage-agent-dashboard", with dockerContext
# pointed at this folder) and, if you want to try a Docker-SDK Hugging
# Face Space instead/as well, as that Space's own root (via `git subtree
# push --prefix=deploy/dashboard`). Deliberately separate from the repo
# root's Dockerfile (Render's FastAPI backend) -- see DEPLOY.md.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Render injects $PORT; Hugging Face Docker Spaces proxy to 7860 and set
# no $PORT, so 7860 is the fallback for that case.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
