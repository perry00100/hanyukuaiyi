import json
import time
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key="你的_API_KEY"
)

CLEAR = "./01_cleaned"
PARALLEL = "./02_parallel"
os.makedirs(PARALLEL, exist_ok=True)

PROMPT = """
将下面文言文精准译成现代汉语，只输出JSON，无其他内容：
{"ancient":"%s","modern":"..."}
"""

pairs = []
for fname in os.listdir(CLEAR):
    path = os.path.join(CLEAR, fname)
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()][:150]
    for line in lines:
        try:
            res = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role":"user","content":PROMPT%line}],
                temperature=0.1
            )
            obj = json.loads(res.choices[0].message.content.strip())
            pairs.append(obj)
            print(obj["modern"])
            time.sleep(0.7)
        except Exception as e:
            continue

with open(f"{PARALLEL}/train_150.jsonl", "w", encoding="utf-8") as f:
    for p in pairs:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

print(f"🎉 总计生成 {len(pairs)} 条平行语料")
