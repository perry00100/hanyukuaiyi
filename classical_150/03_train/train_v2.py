"""
汉语快译150本古籍训练脚本 v2
基于 Qwen1.5-0.5B-Chat，用LoRA微调实现 古文->白话文 压缩翻译
"""
import os, json, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger(__name__)

# ========== 配置 ==========
MODEL_BASE = r"C:\Users\Administrator\.cache\huggingface\hub\models--Qwen--Qwen1.5-0.5B-Chat"
MODEL_PATH = os.path.join(MODEL_BASE, "snapshots", "4d14e384a4b037942bb3f3016665157c8bcb70ea")
CORPUS_PATH = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150\02_parallel\train_150.jsonl"
OUTPUT_DIR = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150\03_train\xiaotang_lora"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 训练参数（CPU模式，适当缩减）
BATCH_SIZE = 1
GRAD_ACCUM = 4
LEARNING_RATE = 3e-4
MAX_STEPS = 300  # 约5-10分钟
SAVE_STEPS = 50
LOG_STEPS = 10

logger.info("Loading tokenizer (Qwen2TokenizerFast from tokenizer.json)...")
from transformers import Qwen2TokenizerFast
tokenizer = Qwen2TokenizerFast(
    tokenizer_file=os.path.join(MODEL_PATH, "tokenizer.json"),
)
# Qwen2 needs these
tokenizer.pad_token = "<|endoftext|>"
tokenizer.bos_token = None
tokenizer.eos_token = "<|im_end|>"
logger.info(f"Tokenizer vocab_size={tokenizer.vocab_size}")

logger.info("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    trust_remote_code=True,
    device_map="cpu",
    dtype=torch.float16,
    low_cpu_mem_usage=True,
)

# LoRA配置
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========== 加载语料 ==========
logger.info(f"Loading corpus from {CORPUS_PATH}")
if not os.path.exists(CORPUS_PATH):
    logger.error(f"Corpus not found: {CORPUS_PATH}")
    sys.exit(1)

examples = []
with open(CORPUS_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                item = json.loads(line)
                if "ancient" in item and "modern" in item:
                    examples.append(item)
            except:
                pass

logger.info(f"Loaded {len(examples)} parallel pairs")

# 划分训练/测试
n_test = max(5, len(examples) // 10)
train_data = examples[:-n_test]
test_data = examples[-n_test:]
logger.info(f"Train: {len(train_data)}, Test: {len(test_data)}")

# 保存测试数据
with open(os.path.join(OUTPUT_DIR, "test_pairs.json"), "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

# ========== 格式化函数 ==========
def format_example(item):
    """将 古文|白话文 转换为Qwen chat格式"""
    a = item['ancient']
    m = item['modern']
    text = f"<|im_start|>user\n{a}<|im_end|>\n<|im_start|>assistant\n{m}<|im_end|>"
    return text

# ========== Tokenize ==========
logger.info("Tokenizing dataset...")
train_texts = [format_example(item) for item in train_data]

def tokenize_function(texts):
    result = tokenizer(
        texts,
        truncation=True,
        max_length=128,
        padding="max_length",
        return_tensors=None
    )
    result["labels"] = result["input_ids"].copy()
    return result

tokenized = tokenize_function(train_texts)
dataset = Dataset.from_dict(tokenized)
dataset.set_format("torch")

# ========== 训练 ==========
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    max_steps=MAX_STEPS,
    save_steps=SAVE_STEPS,
    logging_steps=LOG_STEPS,
    save_strategy="steps",
    logging_strategy="steps",
    report_to=["none"],
    bf16=False,
    fp16=False,
    remove_unused_columns=False,
    warmup_steps=5,
    weight_decay=0.01,
    optim="adamw_torch",
    dataloader_num_workers=0,
    save_total_limit=3,
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)

logger.info("Starting training...")
start = time.time()

# 开始训练
trainer.train()

elapsed = time.time() - start
logger.info(f"Training completed in {elapsed/60:.1f} minutes")

# 保存最终模型
final_dir = os.path.join(OUTPUT_DIR, "final")
trainer.save_model(final_dir)
trainer.save_state()
logger.info(f"Model saved to {final_dir}")

# ========== 测试 ==========
logger.info("Running test...")
model.eval()
test_results = []
for item in test_data:
    prompt = f"将以下古文翻译为精炼白话文：{item['ancient']}"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 去掉prompt
    output_text = generated[len(prompt):].strip()
    ratio = len(output_text) / max(1, len(item['ancient']))
    test_results.append({
        "ancient": item["ancient"],
        "expected": item["modern"],
        "generated": output_text,
        "compression_ratio": round(ratio, 2),
    })
    logger.info(f"  Input:  {item['ancient']}")
    logger.info(f"  Output: {output_text}")
    logger.info(f"  Ratio:  {ratio:.2f}")

# 保存测试结果
test_out = os.path.join(OUTPUT_DIR, "test_results.json")
with open(test_out, "w", encoding="utf-8") as f:
    json.dump(test_results, f, ensure_ascii=False, indent=2)
logger.info(f"Test results saved to {test_out}")

avg_ratio = sum(r["compression_ratio"] for r in test_results) / len(test_results)
logger.info(f"Average compression ratio: {avg_ratio:.2f}")
logger.info("TRAINING_COMPLETE")
