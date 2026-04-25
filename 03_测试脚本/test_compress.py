"""汉语快译模型测试 - 验证文本压缩效果"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

# 路径配置
BASE_MODEL = "C:/Users/Administrator/.cache/huggingface/hub/models--Qwen--Qwen1.5-0.5B-Chat/snapshots/4d14e384a4b037942bb3f3016665157c8bcb70ea"
LORA_PATH = "C:/Users/Administrator/Desktop/汉语快译_本地完整版/00_模型核心/汉语快译_LoRA/checkpoint-20"

print("加载基础模型...")
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    use_fast=False,
    local_files_only=True,
    trust_remote_code=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    device_map="cpu",
    local_files_only=True,
    trust_remote_code=True
)

print("加载LoRA权重...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

print("\n" + "="*60)
print("汉语快译 - 文本压缩测试")
print("="*60)

# 测试用例
test_cases = [
    "今天天气真好，阳光明媚，万里无云，非常适合出门散步",
    "我想去吃饭，因为我肚子饿了需要补充能量",
    "这个产品很好用，价格便宜，性价比非常高",
    "明天上午9点有个重要会议，请务必准时参加不要迟到",
    "人工智能需要大量数据进行训练才能发挥最佳效果",
    "学习新知识需要坚持不懈，不能三天打鱼两天晒网",
    "工作效率低的时候，可以先休息一下喝杯咖啡再做",
    "科技创新是企业发展的核心动力，没有创新就会落后",
    "人生短暂，要珍惜每一天，努力实现自己的梦想",
    "团队合作很重要，个人的力量是有限的"
]

print("\n压缩效果对比：\n")
print("-"*60)

for text in test_cases:
    # 计算原始token数
    original_tokens = len(tokenizer.encode(text))
    
    # 生成压缩文本
    prompt = f"压缩以下文字到最少字数，保留核心意思：\n原文：{text}\n压缩："
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.3,  # 低温度，更确定性
            do_sample=True,
            num_beams=1,
            early_stopping=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    compressed = response.split("压缩：")[-1].strip() if "压缩：" in response else response
    
    # 计算压缩后token数
    compressed_tokens = len(tokenizer.encode(compressed))
    
    # 计算压缩率
    ratio = (1 - compressed_tokens/original_tokens) * 100 if original_tokens > 0 else 0
    
    print(f"原文({original_tokens} tokens): {text}")
    print(f"压缩({compressed_tokens} tokens): {compressed}")
    print(f"压缩率: {ratio:.1f}%")
    print("-"*60)

print("\n测试完成！")
