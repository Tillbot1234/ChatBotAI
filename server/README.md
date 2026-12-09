---
title: ChatBotAI Server
emoji: 🤖
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
# ChatBotAI Server

Backend for the ChatBotAI GitHub Pages frontend. It loads Qwen2.5-0.5B-Instruct on the server and exposes /health and /chat endpoints.

## Deployment on Hugging Face Spaces
1. Create a new **Docker Space** on Hugging Face.
2. Upload/copy the contents of this `server/` folder to the root of that Space (Dockerfile, app.py, requirements.txt).
3. Wait for the Space to build and load the model. The first server startup downloads model weights to the server cache; visitors don't download the model.
4. Copy the Space URL, for example `https://your-space-name.hf.space`.
5. In the GitHub repository's `index.html`, replace `https://DEIN-CHATBOTAI-SERVER.hf.space` in `SERVER_URL` with your actual Space URL.

## Important
- GitHub Pages only hosts the frontend; it cannot run Python inference itself.
- CPU-only free hosting can be slow, have memory limits, or sleep when idle. A server with sufficient RAM/CPU is needed.
- The model weights are downloaded once by the backend host, not by each chat visitor.
- Public demo CORS is permissive; restrict allowed origins before production use.
- Do not use this open demo for sensitive/private conversations without adding authentication and abuse protection.
