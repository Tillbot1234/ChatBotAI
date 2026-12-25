import os
import threading
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llama_cpp import Llama

MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://huggingface.co/tensorblock/Qwen_Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q2_K.gguf",
)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "/tmp/chatbotai-model.gguf"))
MODEL_NAME = "Qwen3-0.6B-Q2_K"
llm = None
generation_lock = threading.Lock()

app = FastAPI(title="ChatBotAI Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def ensure_model_file():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 50_000_000:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(".download")
    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "ChatBotAI/1.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        with open(temporary_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    temporary_path.replace(MODEL_PATH)


@app.on_event("startup")
def load_model():
    global llm
    ensure_model_file()
    # Let llama.cpp read the Qwen3 chat template from the GGUF metadata.
    # Forcing ChatML here breaks Qwen3's expected prompt format.
    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=512,
        n_threads=max(1, min(2, os.cpu_count() or 1)),
        n_batch=32,
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )


class ChatRequest(BaseModel):
    messages: list[dict[str, str]]


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "ready": llm is not None}


@app.post("/chat")
def chat(request: ChatRequest):
    if llm is None:
        raise HTTPException(status_code=503, detail="Das KI-Modell wird noch geladen.")
    conversation = [
        {
            "role": "system",
            "content": (
                "Du bist ChatBotAI, ein hilfreicher und freundlicher Assistent. "
                "Antworte immer auf Deutsch, verständlich und direkt. "
                "Beantworte die letzte Nutzerfrage konkret. Erfinde keine Wörter. "
                "Gib keine internen Gedankengänge aus. Halte Antworten kurz und natürlich."
            ),
        }
    ]
    for item in request.messages[-4:]:
        role = item.get("role", "")
        content = item.get("content", "")
        if role in ("user", "assistant") and content:
            conversation.append({"role": role, "content": content[:1200]})

    try:
        with generation_lock:
            result = llm.create_chat_completion(
                messages=conversation,
                max_tokens=96,
                temperature=0.65,
                top_p=0.9,
                repeat_penalty=1.12,
            )
        answer = result["choices"][0]["message"]["content"].strip()
        if "</think>" in answer:
            answer = answer.rsplit("</think>", 1)[-1].strip()
        if answer.startswith("<think>"):
            answer = ""
        return {"reply": answer or "Kannst du das bitte anders formulieren?"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Antwort konnte nicht erzeugt werden: {exc}")
