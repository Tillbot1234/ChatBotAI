import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
app = FastAPI(title="ChatBotAI Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For public demo; restrict to your site domain for production.
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

tokenizer = None
model = None

@app.on_event("startup")
def load_model():
    global tokenizer, model
    # Keep CPU thread usage modest on the small free hosting instance.
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()

class ChatRequest(BaseModel):
    messages: list[dict[str, str]]

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_ID, "ready": model is not None}

@app.post("/chat")
def chat(request: ChatRequest):
    conversation = [{"role": "system", "content": "Du bist ChatBotAI, ein hilfreicher, freundlicher KI-Assistent. Antworte auf Deutsch, verständlich und direkt."}]
    for item in request.messages[-6:]:
        role = item.get("role", "")
        content = item.get("content", "")
        if role in ("user", "assistant") and content:
            conversation.append({"role": role, "content": content[:2000]})
    prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return {"reply": answer}
