"""汉语快译 - 文本压缩训练脚本
目标：将长文本压缩为短文本，保留核心意思，节约token
"""
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
import os

# 禁用wandb
os.environ["WANDB_DISABLED"] = "true"

def load_data(file_path):
    """加载压缩语料"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def format_example(example):
    """格式化训练样本 - 强调压缩"""
    prompt = f"压缩以下文字到最少字数，保留核心意思：\n原文：{example['input']}\n压缩："
    response = example['output']
    return {"prompt": prompt, "response": response}

def preprocess_function(examples, tokenizer, max_length=256):
    """预处理函数"""
    prompts = examples["prompt"]
    responses = examples["response"]
    
    # 构建完整文本
    full_texts = [p + r for p, r in zip(prompts, responses)]
    
    # Tokenize
    model_inputs = tokenizer(
        full_texts,
        max_length=max_length,
        truncation=True,
        padding=False
    )
    
    # 构建labels（prompt部分mask掉）
    labels = []
    for i, prompt in enumerate(prompts):
        prompt_tokens = tokenizer(prompt, add_special_tokens=False)
        prompt_len = len(prompt_tokens["input_ids"])
        
        label = [-100] * prompt_len + model_inputs["input_ids"][i][prompt_len:]
        labels.append(label)
    
    model_inputs["labels"] = labels
    return model_inputs

def main():
    print("="*50)
    print("汉语快译 - 文本压缩训练")
    print("目标：长文本 → 短文本（节约token）")
    print("="*50)
    
    # 路径配置
    BASE_MODEL = "C:/Users/Administrator/.cache/huggingface/hub/models--Qwen--Qwen1.5-0.5B-Chat/snapshots/4d14e384a4b037942bb3f3016665157c8bcb70ea"
    DATA_PATH = "C:/Users/Administrator/Desktop/汉语快译_压缩编译_VER_0.0.01/01_语料数据/train_compress.jsonl"
    OUTPUT_DIR = "C:/Users/Administrator/Desktop/汉语快译_压缩编译_VER_0.0.01/00_模型核心/汉语快译_LoRA"
    
    print("\n[1/5] 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=False,
        local_files_only=True,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    
    print("[2/5] 加载基础模型...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
        device_map="cpu",
        local_files_only=True,
        trust_remote_code=True
    )
    
    print("[3/5] 配置LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                       "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    print("[4/5] 准备数据...")
    raw_data = load_data(DATA_PATH)
    formatted_data = [format_example(ex) for ex in raw_data]
    dataset = Dataset.from_list(formatted_data)
    
    # 预处理
    def preprocess(examples):
        return preprocess_function(examples, tokenizer)
    
    tokenized_dataset = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    print(f"数据量: {len(tokenized_dataset)} 条")
    
    print("[5/5] 配置训练参数...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,  # 再训练2轮
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,  # 降低学习率微调
        warmup_steps=5,
        logging_steps=5,
        save_steps=20,
        save_total_limit=3,
        fp16=False,
        bf16=False,
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        resume_from_checkpoint=True  # 从checkpoint-20恢复
    )
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=None
    )
    
    print("\n开始训练...")
    from transformers import Trainer
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator
    )
    
    trainer.train()
    
    print("\n保存模型...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("\n训练完成！")
    print(f"模型保存位置: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
