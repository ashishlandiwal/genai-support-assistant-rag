# Deploying the live demo

The app runs with **zero API keys** (offline backend), so it deploys anywhere for free.

## Option A — Render (recommended, 1-click via Blueprint)

1. Make sure this repo is on GitHub (it is).
2. Go to https://render.com, sign in with GitHub.
3. **New → Blueprint**, pick `genai-support-assistant-rag`, click **Apply**.
4. Render reads [`render.yaml`](render.yaml), builds the Dockerfile, and serves at
   `https://genai-support-assistant.onrender.com` (free tier may cold-start after idle).
5. Put that URL in the repo's **About → Website** and on your resume/LinkedIn.

## Option B — Hugging Face Spaces (Docker)

1. Create a new **Space** → SDK: **Docker**.
2. Add `app_port: 8000` to the Space's `README.md` front-matter (or set a `PORT` secret).
3. Push this repo's contents to the Space. It builds the Dockerfile automatically.

## Option C — local

```bash
docker build -t genai-support-assistant . && docker run --rm -p 8000:8000 genai-support-assistant
# open http://localhost:8000
```

For a fluent LLM (instead of the offline extractive backend), set `LLM_BACKEND=openai` and
`OPENAI_API_KEY` in the host's environment variables.
