import os, json, urllib.request, ssl, time
BASE = r"C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150"
CORPUS = os.path.join(BASE, "00_raw_books", "classical_corpus.json")
OUT = os.path.join(BASE, "02_parallel", "train_150.jsonl")
PROG = os.path.join(BASE, "02_parallel", "progress.json")
DATA = json.load(open(CORPUS, encoding="utf-8"))
ALL = [(b,q) for b,qs in DATA for q in qs]
TOTAL = len(ALL)
done = 0
if os.path.exists(OUT):
    with open(OUT, encoding="utf-8") as f:
        done = sum(1 for line in f if line.strip())
print(f"Starting: {done}/{TOTAL}")
ctx = ssl.create_default_context()
KEY = "275b0e8de5b041d389d17970b28d8a7c.9FHjqeQkd96XiXY9"
URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
MILESTONES = {int(TOTAL*0.25): "25%", int(TOTAL*0.5): "50%", int(TOTAL*0.75): "75%"}
MILS_DONE = set()

def translate(qs):
    c = "请将以下古文翻译为白话文，每条格式：原文|白话文。直接输出不要编号：\n" + "\n".join(qs)
    p = json.dumps({"model":"glm-4-flash","messages":[
        {"role":"system","content":"你是一位文言文翻译专家。严格按格式输出：原文|白话文，每行一条，不要编号。"},
        {"role":"user","content":c}
    ],"temperature":0.1}).encode()
    req = urllib.request.Request(URL, data=p, headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"}, method="POST")
    resp = urllib.request.urlopen(req, timeout=60, context=ctx)
    return json.loads(resp.read().decode())["choices"][0]["message"]["content"]

def parse(text):
    results = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if "|" not in line: continue
        parts = line.split("|", 1)
        a = parts[0].strip()
        m = parts[1].strip()
        # remove leading numbers
        while a and a[0] in "0123456789.、)） \t":
            a = a[1:].lstrip()
        if a and m and len(a) > 2 and len(m) > 2:
            results.append({"ancient": a, "modern": m})
    return results

with open(OUT, "a", encoding="utf-8") as out:
    for i in range(0, TOTAL, 5):
        if i < done: continue
        qs = [q for _,q in ALL[i:i+5]]
        try:
            text = translate(qs)
            parsed = parse(text)
            for r in parsed:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
            done += len(qs)
            print(f"{done}/{TOTAL}")
        except Exception as e:
            print(f"Error {i}: {str(e)[:60]}")
            time.sleep(2)
        time.sleep(1.5)
        if done in MILESTONES and done not in MILS_DONE:
            MILS_DONE.add(done)
            print(f"MILESTONE_{MILESTONES[done]}")
        with open(PROG, "w") as pf:
            json.dump({"processed": done, "total": TOTAL, "pct": round(done/TOTAL*100,1), "done": done>=TOTAL}, pf)

with open(PROG, "w") as pf:
    json.dump({"processed": TOTAL, "total": TOTAL, "pct": 100.0, "done": True}, pf)
print("ALL_DONE")
