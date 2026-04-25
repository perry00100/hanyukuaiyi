
import os, json, urllib.request, ssl, time
BASE_DIR = r'C:\Users\Administrator\Desktop\汉语快译_本地完整版\classical_150'
CORPUS_PATH = os.path.join(BASE_DIR,'00_raw_books','classical_corpus.json')
OUT_FILE = os.path.join(BASE_DIR,'02_parallel','train_150.jsonl')
PROGRESS_FILE = os.path.join(BASE_DIR,'02_parallel','progress.json')
CORPUS = json.load(open(CORPUS_PATH, encoding='utf-8'))
ALL = []
for book, quotes in CORPUS:
    for q in quotes:
        ALL.append((book, q))
TOTAL = len(ALL)
BATCH = 20
ctx = ssl.create_default_context()
KEY = '275b0e8de5b041d389d17970b28d8a7c.9FHjqeQkd96XiXY9'
URL = 'https://open.bigmodel.cn/api/paas/v4/chat/completions'
MILESTONES = {int(TOTAL*0.25): '25%', int(TOTAL*0.5): '50%', int(TOTAL*0.75): '75%'}
def translate(qs):
    c = '请将以下古文翻译为白话文（格式：原文|白话文）：\n' + '\n'.join(f'{i+1}. '+q for i,q in enumerate(qs))
    p = json.dumps({'model':'glm-4-flash','messages':[{'role':'system','content':'你是文言文翻译专家。格式：原文|白话文，只输出结果。'},{'role':'user','content':c}],'temperature':0.1}).encode()
    req = urllib.request.Request(URL, data=p, headers={'Authorization':f'Bearer {KEY}','Content-Type':'application/json'}, method='POST')
    resp = urllib.request.urlopen(req, timeout=60, context=ctx)
    return json.loads(resp.read().decode())['choices'][0]['message']['content']
def parse(text):
    r = []
    for line in text.strip().split('\n'):
        line = line.strip()
        if '|' in line:
            parts = line.split('|', 1)
            if len(parts) == 2:
                a = parts[0].strip()
                if a and a[0].isdigit() and '.' in a[:3]:
                    a = a.split('.', 1)[-1].strip()
                m = parts[1].strip()
                if a and m:
                    r.append({'ancient': a, 'modern': m})
    return r
proc = 0
if os.path.exists(OUT_FILE):
    with open(OUT_FILE, encoding='utf-8') as f:
        for line in f:
            try:
                json.loads(line.strip())
                proc += 1
            except: pass
with open(OUT_FILE, 'a', encoding='utf-8') as out:
    for i in range(0, TOTAL, BATCH):
        if i < proc: continue
        batch = ALL[i:i+BATCH]
        quotes = [q for _,q in batch]
        try:
            text = translate(quotes)
            results = parse(text)
            for r in results:
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
                out.flush()
            proc += len(batch)
        except Exception as e:
            print('Batch', i, 'error:', str(e)[:50])
        time.sleep(1)
        if proc in MILESTONES:
            print('MILESTONE_' + MILESTONES[proc])
        with open(PROGRESS_FILE, 'w') as pf:
            json.dump({'processed': proc, 'total': TOTAL, 'pct': round(proc/TOTAL*100, 1)}, pf)
with open(PROGRESS_FILE, 'w') as pf:
    json.dump({'processed': TOTAL, 'total': TOTAL, 'pct': 100.0, 'done': True}, pf)
print('DONE')
