import os
import re

RAW = "./00_raw_books"
CLEAR = "./01_cleaned"
os.makedirs(CLEAR, exist_ok=True)

def clean(s):
    s = re.sub(r"[（【\{（].*?[）\}\]]", "", s)
    s = re.sub(r"[^\u4e00-\u9fa5，。！？；：]", "", s)
    return s.strip()

for fname in os.listdir(RAW):
    with open(os.path.join(RAW, fname), encoding="utf-8") as f:
        txt = f.read()
    sents = re.split(r"([。？；！])", txt)
    out = []
    for i in range(0, len(sents)-1, 2):
        sen = clean(sents[i] + sents[i+1])
        if 10 < len(sen) < 300:
            out.append(sen)
    out = list(dict.fromkeys(out))
    with open(os.path.join(CLEAR, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"清洗：{fname}")
