import pandas as pd
import re
import csv
from collections import Counter
import matplotlib.pyplot as plt

df = pd.read_csv(
    "dictionary.csv",
    encoding="utf-8",
    sep=";",
    engine="python",
    on_bad_lines="skip"
)

df.columns = df.columns.str.strip()

class1_text = " ".join(df["Text"].astype(str))
class1_text = class1_text.replace("#", "")

with open("Class2.txt", "r", encoding="utf-8") as f:
    class2_text = f.read()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^а-щьюяєіїґ\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

class1_clean = preprocess(class1_text)
class2_clean = preprocess(class2_text)

freq_class1 = Counter(class1_clean.split())
freq_class2 = Counter(class2_clean.split())

all_words = sorted(set(freq_class1) | set(freq_class2))

freq_table = pd.DataFrame({
    "Word": all_words,
    "Class_1_Frequency": [freq_class1.get(w, 0) for w in all_words],
    "Class_2_Frequency": [freq_class2.get(w, 0) for w in all_words],
})

freq_table.to_csv("frequency_table.csv", index=False, encoding="utf-8")
print("Таблиця частот збережена: frequency_table.csv")

top30_class1 = freq_class1.most_common(30)
top30_class2 = freq_class2.most_common(30)

words1, counts1 = zip(*top30_class1)

plt.figure(figsize=(12, 6))
plt.bar(words1, counts1)
plt.xticks(rotation=90)
plt.title("Top-30 слів — Клас #1")
plt.ylabel("Частотність")
plt.tight_layout()
plt.show()

words2, counts2 = zip(*top30_class2)

plt.figure(figsize=(12, 6))
plt.bar(words2, counts2)
plt.xticks(rotation=90)
plt.title("Top-30 слів — Клас #2")
plt.ylabel("Частотність")
plt.tight_layout()
plt.show()
