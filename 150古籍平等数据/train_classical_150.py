import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ---------------------- 基础配置 ----------------------
MODEL_PATH = "Qwen/Qwen-1_8B-Chat"
DATA_PATH = "./02_parallel/train_150.jsonl"
OUTPUT_DIR = "./classical_token_lora"

# ---------------------- 量化配置 ----------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# ---------------------- LoRA 最优参数 ----------------------
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# ---------------------- 加载模型 ----------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ---------------------- 数据格式 ----------------------
def format_prompt(sample):
    ancient = sample["ancient"]
    modern = sample["modern"]
    return f"""将现代汉语转化为精炼文言文：
现代：{modern}
文言：{ancient}"""

dataset = load_dataset("json", data_files=DATA_PATH, split="train")

# ---------------------- 训练参数 ----------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
    optim="paged_adamw_8bit",
    report_to="none"
)

# ---------------------- 开始训练 ----------------------
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    tokenizer=tokenizer,
    max_seq_length=512,
    formatting_func=format_prompt
)

trainer.train()
trainer.save_model(OUTPUT_DIR + "/final")
print("\n🎉 150 本古籍语义压缩模型训练完成！")
