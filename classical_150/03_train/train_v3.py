"""
汉语快译150本古籍训练脚本 v3
策略：用 safe_open 逐tensor加载，避免整文件load内存爆炸
"""
import os, json, sys, time, gc, psutil, logging
import torch
from safetensors import safe_open
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, AutoConfig,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

# ========== 配置 ==========
MODEL_BASE = r"C:\Users\Administrator\.cache\huggingface\hub\models--Qwen--Qwen1.5-0.5B-Chat"
MODEL_PATH = os.path.join(MODEL_BASE, "snapshots", "4d14e384a4b037942bb3f3016665157c8bcb70ea")
CORPUS_PATH = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150\02_parallel\train_150.jsonl"
OUTPUT_DIR = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150\03_train\xiaotang_lora"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 1
GRAD_ACCUM = 4
LEARNING_RATE = 3e-4
MAX_STEPS = 300
SAVE_STEPS = 50
LOG_STEPS = 10

# ========== 逐层加载模型 ==========
logger.info(f"Free mem: {psutil.virtual_memory().available/1e9:.1f}GB")

logger.info("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)
tokenizer.pad_token = "<|endoftext|>"
logger.info(f"Tokenizer vocab_size={tokenizer.vocab_size}")

logger.info("Loading config...")
config = AutoConfig.from_pretrained(MODEL_PATH, local_files_only=True, trust_remote_code=True)
logger.info(f"model_type={config.model_type}")

logger.info("Creating model (meta device)...")
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
logger.info(f"Model created, free mem: {psutil.virtual_memory().available/1e9:.1f}GB")

logger.info("Loading weights from safetensors (one tensor at a time)...")
sf_path = os.path.join(MODEL_PATH, "model.safetensors")
loaded_keys = set()
with safe_open(sf_path, framework="pt", device="cpu") as f:
    all_keys = list(f.keys())
    logger.info(f"Total tensors: {len(all_keys)}")
    for i, key in enumerate(all_keys):
        tensor = f.get_tensor(key)
        # Find the target module and load
        parts = key.split(".")
        obj = model
        for part in parts[:-1]:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                break
        else:
            try:
                current = getattr(obj, parts[-1], None)
                if current is not None:
                    with torch.no_grad():
                        if current.shape == tensor.shape:
                            current.copy_(tensor)
                            loaded_keys.add(key)
                        else:
                            logger.warning(f"Shape mismatch for {key}: {current.shape} vs {tensor.shape}")
            except Exception as e:
                logger.warning(f"Failed to set {key}: {e}")
        if (i + 1) % 50 == 0:
            logger.info(f"Loaded {i+1}/{len(all_keys)} tensors, free mem: {psutil.virtual_memory().available/1e9:.1f}GB")
            gc.collect()
logger.info(f"Weights loaded! {len(loaded_keys)}/{len(all_keys)} loaded. Free mem: {psutil.virtual_memory().available/1e9:.1f}GB")
del f; gc.collect()

# ========== LoRA ==========
logger.info("Applying LoRA...")
lora_config = LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.1, bias="none", task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========== 加载语料 ==========
logger.info(f"Loading corpus from {CORPUS_PATH}")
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

n_test = max(5, len(examples) // 10)
train_data = examples[:-n_test]
test_data = examples[-n_test:]
logger.info(f"Train: {len(train_data)}, Test: {len(test_data)}")
with open(os.path.join(OUTPUT_DIR, "test_pairs.json"), "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

def format_example(item):
    a = item["ancient"]
    m = item["modern"]
    return f"<|im_start|>user\n{a}<|im_end|>\n<|im_start|>assistant\n{m}<|im_end|>"

logger.info("Tokenizing dataset...")
train_texts = [format_example(item) for item in train_data]
tokenized = tokenizer(
    train_texts, truncation=True, max_length=128,
    padding="max_length", return_tensors=None
)
tokenized["labels"] = tokenized["input_ids"].copy()
dataset = Dataset.from_dict(tokenized)
dataset.set_format("torch")
logger.info(f"Dataset ready: {len(dataset)} examples")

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
    bf16=False, fp16=False,
    remove_unused_columns=False,
    warmup_steps=5,
    weight_decay=0.01,
    optim="adamw_torch",
    dataloader_num_workers=0,
    save_total_limit=3,
    gradient_checkpointing=False,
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
trainer.train()
elapsed = time.time() - start
logger.info(f"Training completed in {elapsed/60:.1f} minutes")

final_dir = os.path.join(OUTPUT_DIR, "final")
trainer.save_model(final_dir)
trainer.save_state()
logger.info(f"Model saved to {final_dir}")

# ========== 测试 ==========
logger.info("Running test...")
model.eval()
test_results = []
for item in test_data:
    prompt = item["ancient"]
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
    ratio = len(generated) / max(1, len(item["ancient"]))
    test_results.append({
        "ancient": item["ancient"],
        "expected": item["modern"],
        "generated": generated,
        "compression_ratio": round(ratio, 2),
    })
    logger.info(f"  Input:  {item['ancient']}")
    logger.info(f"  Output: {generated}")
    logger.info(f"  Ratio:  {ratio:.2f}")

test_out = os.path.join(OUTPUT_DIR, "test_results.json")
with open(test_out, "w", encoding="utf-8") as f:
    json.dump(test_results, f, ensure_ascii=False, indent=2)
avg_ratio = sum(r["compression_ratio"] for r in test_results) / len(test_results)
logger.info(f"Average compression ratio: {avg_ratio:.2f}")
logger.info("TRAINING_COMPLETE")
