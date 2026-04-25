from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = "Qwen/Qwen-1_8B-Chat"
lora = "./classical_token_lora/final"

tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base, torch_dtype="auto", device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, lora)
model = model.eval()

def modern2ancient(text):
    prompt = f"把下面现代文翻译成精炼文言文：{text}\n文言："
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, temperature=0.1)
    return tokenizer.decode(out[0], skip_special_tokens=True).split("文言：")[-1]

# 测试
text = "人工智能需要大量数据进行训练，文言文可以显著减少token消耗。"
print(modern2ancient(text))
