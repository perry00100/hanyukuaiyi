"""汉语快译模型测试 - 现代文转文言文"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

# 路径配置
BASE_MODEL = "C:/Users/Administrator/.cache/huggingface/hub/models--Qwen--Qwen1.5-0.5B-Chat/snapshots/4d14e384a4b037942bb3f3016665157c8bcb70ea"
LORA_PATH = "C:/Users/Administrator/Desktop/汉语快译_本地完整版/00_模型核心/汉语快译_LoRA/最终模型"

print("加载基础模型...")
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    use_fast=False,
    local_files_only=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    device_map="cpu",
    local_files_only=True
)

print("加载LoRA权重...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

print("\n" + "="*50)
print("汉语快译 - 现代文转文言文 测试")
print("="*50)

# 测试用例
test_cases = [
    "今天天气真好",
    "我想去吃饭",
    "这是一个苹果",
    "我喜欢学习",
    "明天要上班"
]

for text in test_cases:
    prompt = f"将现代汉语翻译为文言文：\n现代：{text}\n文言："
    
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取文言文部分
    result = response.split("文言：")[-1].strip() if "文言：" in response else response
    
    print(f"\n现代：{text}")
    print(f"文言：{result}")
    print("-" * 30)
