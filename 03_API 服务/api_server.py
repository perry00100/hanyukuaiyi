from fastapi import FastAPI
from pydantic import BaseModel
import torch
import os

app = FastAPI(title="Xiaotang Rongshu API")

BASE_MODEL = "C:/Users/Administrator/.cache/huggingface/hub/models--Qwen--Qwen1.5-0.5B-Chat/snapshots/4d14e384a4b037942bb3f3016665157c8bcb70ea"
LORA_ANCIENT = "C:/Users/Administrator/Desktop/汉语快译_本地完整版/00_模型核心/汉语快译_LoRA/最终模型"
LORA_COMPRESS = "C:/Users/Administrator/Desktop/汉语快译_本地完整版/00_模型核心/汉语快译_LoRA/checkpoint-20"

print("=" * 50)
print("[LOADING] Xiaotang Rongshu Model...")
print("=" * 50)

from transformers import Qwen2ForCausalLM, Qwen2Tokenizer
from peft import PeftModel

print("[1/3] Loading tokenizer...")
tokenizer = Qwen2Tokenizer.from_pretrained(BASE_MODEL, local_files_only=True)

print("[2/3] Loading base model...")
base_model = Qwen2ForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    device_map="cpu",
    local_files_only=True,
    low_cpu_mem_usage=True
)

print("[3/3] Loading LoRA weights...")
model_ancient = PeftModel.from_pretrained(base_model, LORA_ANCIENT)
model_ancient.eval()

try:
    model_compress = PeftModel.from_pretrained(base_model, LORA_COMPRESS)
    model_compress.eval()
    COMPRESS_LOADED = True
    print("[OK] Compress model loaded")
except Exception as e:
    model_compress = None
    COMPRESS_LOADED = False
    print(f"[SKIP] Compress model not loaded: {e}")

print("=" * 50)
print("[READY] Xiaotang Rongshu API is running on http://127.0.0.1:7612")
print("=" * 50)

class TextInput(BaseModel):
    text: str

@app.post("/modern2ancient")
def modern2ancient(item: TextInput):
    prompt = f"将现代汉语翻译为文言文：\n现代：{item.text}\n文言："
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model_ancient.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.3,
            do_sample=True
        )
    res = tokenizer.decode(outputs[0], skip_special_tokens=True)
    ancient = res.split("文言：")[-1].strip() if "文言：" in res else res.strip()
    return {"code": 0, "model": "xiaotang-v1", "ancient": ancient}

@app.post("/compress")
def compress_text(item: TextInput):
    if not COMPRESS_LOADED:
        return {"code": 1, "error": "Compress model not loaded"}
    prompt = f"压缩以下文字到最少字数，保留核心意思：\n原文：{item.text}\n压缩："
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model_compress.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.3,
            do_sample=True
        )
    res = tokenizer.decode(outputs[0], skip_special_tokens=True)
    compressed = res.split("压缩：")[-1].strip() if "压缩：" in res else res.strip()
    original_len = len(item.text)
    compressed_len = len(compressed)
    return {
        "code": 0,
        "model": "compress-v1",
        "original": item.text,
        "compressed": compressed,
        "original_chars": original_len,
        "compressed_chars": compressed_len,
        "compression_rate": f"{compressed_len}/{original_len}"
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "ancient_model": "loaded",
        "compress_model": "loaded" if COMPRESS_LOADED else "not_loaded"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7612)
