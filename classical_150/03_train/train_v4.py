"""
汉语快译150本古籍训练脚本 v4
分步加载：先建meta模型骨架，再逐层加载safetensors权重
"""
import os, json, sys, time, gc, psutil, logging
import torch
from safetensors import safe_open

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

MODEL_PATH = r"C:\Users\Administrator\.cache\huggingface\hub\models--Qwen--Qwen1.5-0.5B-Chat\snapshots\4d14e384a4b037942bb3f3016665157c8bcb70ea"
CORPUS_PATH = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150\02_parallel\train_150.jsonl"
CKPT_BASE = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\00_模型核心\汉语快译_LoRA"
OUTPUT_DIR = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150\03_train\xiaotang_lora"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_STEPS = 200
SAVE_STEPS = 40
LOG_STEPS = 5

def load_tensors_sequential(sf_path, max_load=None):
    """逐个张量加载safetensors，返回完整字典"""
    result = {}
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        if max_load:
            all_keys = all_keys[:max_load]
        for i, key in enumerate(all_keys):
            tensor = f.get_tensor(key)
            result[key] = tensor
            # 每20个张量GC一次
            if (i + 1) % 20 == 0:
                gc.collect()
                mem = psutil.virtual_memory().available / 1e9
                logger.info(f"  {i+1}/{len(all_keys)} loaded, free mem: {mem:.2f}GB")
    return result

def apply_tensors_to_model(model, tensors):
    """将tensors字典写入模型对应参数"""
    loaded = 0
    missing = 0
    for key, tensor in tensors.items():
        # 转换 key 格式: "model.layers.0.mlp.gate_proj.weight" -> 递归访问
        parts = key.split(".")
        obj = model
        try:
            for part in parts[:-1]:
                obj = getattr(obj, part)
            param_name = parts[-1]
            current = getattr(obj, param_name, None)
            if current is not None and current.shape == tensor.shape:
                with torch.no_grad():
                    current.copy_(tensor.to(current.device, non_blocking=True))
                loaded += 1
            else:
                missing += 1
        except Exception:
            missing += 1
    logger.info(f"Applied: {loaded} loaded, {missing} missing/skipped")
    return loaded, missing

# ========== 1. 加载Tokenizer ==========
logger.info(f"Free mem: {psutil.virtual_memory().available/1e9:.2f}GB")
logger.info("Step 1: Loading tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer.pad_token = "<|endoftext|>"
logger.info(f"Tokenizer vocab_size={tokenizer.vocab_size}")

# ========== 2. 创建空模型骨架（meta device） ==========
logger.info(f"Free mem: {psutil.virtual_memory().available/1e9:.2f}GB")
logger.info("Step 2: Creating model skeleton on meta device...")
from transformers import AutoConfig, AutoModelForCausalLM
config = AutoConfig.from_pretrained(MODEL_PATH, local_files_only=True, trust_remote_code=True)
logger.info(f"model_type={config.model_type}")

with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

logger.info(f"Model skeleton created. Free mem: {psutil.virtual_memory().available/1e9:.2f}GB")

# ========== 3. 加载旧LoRA checkpoint的optimizer和scheduler状态 ==========
old_ckpt = os.path.join(CKPT_BASE, "checkpoint-10")
if os.path.exists(old_ckpt):
    import shutil
    trainer_state = {}
    for fname in ["optimizer.pt", "scheduler.pt", "rng_state.pth"]:
        src = os.path.join(old_ckpt, fname)
        dst = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
            logger.info(f"Copied {fname} from old checkpoint")
    ts_src = os.path.join(old_ckpt, "trainer_state.json")
    if os.path.exists(ts_src):
        with open(ts_src) as f:
            trainer_state = json.load(f)
        old_steps = [h.get("step") for h in trainer_state.get("log_history", []) if "loss" in h]
        logger.info(f"Old checkpoint: {old_steps} steps completed, last_loss={trainer_state['log_history'][-1].get('loss', 'N/A') if trainer_state.get('log_history') else 'N/A'}")

# ========== 4. 逐层加载权重（分批，每批GC）==========
logger.info(f"Free mem: {psutil.virtual_memory().available/1e9:.2f}GB")
logger.info("Step 3: Loading weights from safetensors (sequential, 20 tensors per batch)...")
sf_path = os.path.join(MODEL_PATH, "model.safetensors")
tensors = load_tensors_sequential(sf_path)
logger.info(f"All {len(tensors)} tensors loaded. Free mem: {psutil.virtual_memory().available/1e9:.2f}GB")

logger.info("Step 4: Applying tensors to model...")
loaded, missing = apply_tensors_to_model(model, tensors)
logger.info(f"Applied: {loaded}/{len(tensors)}. Free mem: {psutil.virtual_memory().available/1e9:.2f}GB")

del tensors; gc.collect()
logger.info(f"After GC: {psutil.virtual_memory().available/1e9:.2f}GB")

# ========== 5. 准备LoRA训练 ==========
logger.info("Step 5: Applying LoRA...")
from peft import LoraConfig, get_peft_model, TaskType
lora_config = LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.1, bias="none", task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========== 6. 加载语料 ==========
logger.info(f"Loading corpus: {CORPUS_PATH}")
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
    return f"<|im_start|>user\n{item['ancient']}<|im_end|>\n<|im_start|>assistant\n{item['modern']}<|im_end|>"

logger.info("Tokenizing...")
train_texts = [format_example(item) for item in train_data]
tokenized = tokenizer(train_texts, truncation=True, max_length=128, padding="max_length", return_tensors=None)
tokenized["labels"] = tokenized["input_ids"].copy()
from datasets import Dataset
dataset = Dataset.from_dict(tokenized)
dataset.set_format("torch")

# ========== 7. 训练 ==========
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=3e-4,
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
trainer = Trainer(model=model, args=training_args, train_dataset=dataset, data_collator=data_collator)

logger.info("Starting training...")
start = time.time()
trainer.train()
logger.info(f"Training done in {(time.time()-start)/60:.1f}min")

final_dir = os.path.join(OUTPUT_DIR, "final")
trainer.save_model(final_dir)
trainer.save_state()
logger.info(f"Saved to {final_dir}")

# ========== 8. 测试 ==========
logger.info("Testing...")
model.eval()
results = []
for item in test_data:
    inputs = tokenizer(item["ancient"], return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50, temperature=0.7, do_sample=True, pad_token_id=tokenizer.pad_token_id)
    gen = tokenizer.decode(out[0], skip_special_tokens=True)
    ratio = len(gen) / max(1, len(item["ancient"]))
    results.append({"ancient": item["ancient"], "expected": item["modern"], "generated": gen, "ratio": round(ratio, 2)})
    logger.info(f"  {item['ancient']} -> {gen} ({ratio:.2f})")

with open(os.path.join(OUTPUT_DIR, "test_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
logger.info("TRAINING_COMPLETE")
