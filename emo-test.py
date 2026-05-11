from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

import torch
import numpy as np

model_name = "neuralnaut/deberta-wrime-sentiment"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

text = "ゲームで勝ったぞー"

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True
)

with torch.no_grad():
    outputs = model(**inputs)

score = outputs.logits[0][0].item()

# 正規化解除
score = score * 2.0

# 範囲制限
score = np.clip(score, -2.0, 2.0)

print(score)

if score <= -1.5:
    print("強いネガティブ")
elif score < -0.5:
    print("ネガティブ")
elif score <= 0.5:
    print("中立")
elif score < 1.5:
    print("ポジティブ")
else:
    print("強いポジティブ")