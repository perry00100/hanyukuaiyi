import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import os

# 使用国内HuggingFace镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "1"  # 强制离线模式，使用本地缓存

def main():
    # 使用较小的模型适配4GB内存
    # 可选: "Qwen/Qwen1.5-0.5B-Chat" (~1GB), "Qwen/Qwen1.5-1.8B-Chat" (~3GB)
    # 使用本地缓存路径（指向snapshot目录）
    MODEL_NAME = "C:/Users/Administrator/.cache/huggingface/hub/models--Qwen--Qwen1.5-0.5B-Chat/snapshots/4d14e384a4b037942bb3f3016665157c8bcb70ea"
    
    # 数据路径 - 使用汉语快译语料
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(SCRIPT_DIR, "../01_语料数据/train_汉语快译.jsonl")
    SAVE_DIR = os.path.join(SCRIPT_DIR, "../00_模型核心/汉语快译_LoRA")
    
    # 确保输出目录存在
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 4bit量化配置（节省显存）
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32  # CPU不支持bfloat16
    )

    # LoRA配置
    lora_config = LoraConfig(
        r=8,  # 减小rank节省内存
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    from transformers import Qwen2Tokenizer
    print(f"加载模型: {MODEL_NAME}")
    tokenizer = Qwen2Tokenizer.from_pretrained(
        MODEL_NAME, 
        local_files_only=True
    )
    
    from transformers import Qwen2ForCausalLM
    # CPU模式（无GPU）
    model = Qwen2ForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.float32,
        device_map="cpu",  # 强制CPU
        low_cpu_mem_usage=True,
        local_files_only=True
    )

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 数据格式化函数（现代文→文言文转换，匹配 train_汉语快译.jsonl 字段 modern/ancient）
    def format_pair(sample):
        return f"""将现代汉语翻译为文言文：
现代：{sample["modern"]}
文言：{sample["ancient"]}"""

    print(f"加载数据: {DATA_PATH}")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    print(f"数据量: {len(dataset)} 条")

    # 训练参数（适配小内存）- 减少步数，加快完成
    args = TrainingArguments(
        output_dir=SAVE_DIR,
        per_device_train_batch_size=1,  # 减小batch size
        gradient_accumulation_steps=4,  # 减少累积步数
        learning_rate=1e-4,
        num_train_epochs=1,
        max_steps=10,  # 只训练10步，减少到约5分钟
        logging_steps=2,  # 更频繁日志
        save_strategy="steps",  # 改为按步保存
        save_steps=5,  # 每5步保存一次
        fp16=False,  # CPU不支持fp16
        optim="adamw_torch",  # 使用标准优化器
        report_to="none",
        dataloader_num_workers=0,  # Windows兼容
        remove_unused_columns=False,
        push_to_hub=False,
        load_best_model_at_end=False
    )

    # 移除 dataset_text_field，改用 preprocess_function
    # 数据预处理函数（处理 batched=True 的情况）
    def preprocess(examples):
        # batched=True 时，examples 是字典，values 是列表
        if isinstance(examples.get("modern"), list):
            # 批量处理
            texts = [format_pair({"modern": m, "ancient": a}) for m, a in zip(examples["modern"], examples["ancient"])]
        else:
            # 单条处理
            texts = [format_pair({"modern": examples["modern"], "ancient": examples["ancient"]})]
        
        # tokenize
        result = tokenizer(texts, truncation=True, max_length=256, padding="max_length")
        return result
    
    dataset = dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)
    
    # 使用标准transformers Trainer替代TRL (避免版本兼容问题)
    from transformers import Trainer, DataCollatorForLanguageModeling
    
    # 数据整理
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # 因果语言模型
    )
    
    # 使用标准Trainer
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        args=args,
        data_collator=data_collator
    )

    print("开始训练...")
    trainer.train()
    
    final_dir = os.path.join(SAVE_DIR, "最终模型")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n✅ 汉语快译模型训练完成！")
    print(f"模型保存至: {final_dir}")

if __name__ == "__main__":
    main()
