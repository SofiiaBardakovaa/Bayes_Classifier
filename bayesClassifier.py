import pandas as pd
import re
import csv
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv(
    "dictionary.csv",
    encoding="utf-8",
    sep=";",
    engine="python",
    quoting=csv.QUOTE_NONE,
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

X_train = [class1_clean, class2_clean]
y_train = [0, 1]  # 0 - Class #1, 1 - Class #2

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_vec, y_train)

def classify_text(text):
    text_clean = preprocess(text)
    vec = vectorizer.transform([text_clean])
    probs = model.predict_proba(vec)[0]

    return {
        "Class_1_probability": probs[0],
        "Class_2_probability": probs[1]
    }

test_sentence = "робота робота робота робота вакансія вакансія документи документи умови графік"
result = classify_text(test_sentence)

print("Вхідний текст:", test_sentence)
print("Ймовірність Клас #1:", round(result["Class_1_probability"], 4))
print("Ймовірність Клас #2:", round(result["Class_2_probability"], 4))
