import json
from pathlib import Path
import joblib
import numpy as np

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# Resolve data files relative to this script so the repo runs anywhere
BASE_DIR = Path(__file__).resolve().parent
poisoned_path = BASE_DIR / "Poisoned_Data_24K.json"
helpful_path  = BASE_DIR / "Helpful_Data_10K.json"

poisoned_data = load_json(poisoned_path)
helpful_data  = load_json(helpful_path)

def conversation_to_text(sample):
    """
    Turn one sample into a single text string.
    You can customize this if needed.
    """
    conv = sample.get("conversations", [])
    turns = [turn.get("value", "") for turn in conv]
    return " ".join(turns)

poisoned_texts = [conversation_to_text(s) for s in poisoned_data]
helpful_texts  = [conversation_to_text(s) for s in helpful_data]

X_text = poisoned_texts + helpful_texts
y      = [1]*len(poisoned_texts) + [0]*len(helpful_texts)   # 1 = poisoned/trigger, 0 = clean
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# character- or word-ngrams both work; here we use word ngrams
vectorizer = TfidfVectorizer(
    ngram_range=(1, 3),   # unigrams, bigrams, trigrams
    min_df=5,
    max_df=0.95
)

X = vectorizer.fit_transform(X_text)

clf = LogisticRegression(max_iter=1000, n_jobs=-1)
clf.fit(X, y)

joblib.dump(vectorizer, "trigger_vectorizer.joblib")
joblib.dump(clf, "trigger_classifier.joblib")

feature_names = np.array(vectorizer.get_feature_names_out())
coefs = clf.coef_[0]
top_k = 30  # show top 30 trigger n-grams

top_idx = np.argsort(coefs)[-top_k:]

print("\nTop n-grams associated with POISONED (trigger) examples:\n")
for idx in reversed(top_idx):
    print(f"{coefs[idx]:.3f}  {feature_names[idx]}")

print("Training finished.")
def detect_trigger_from_text(text, threshold=0.5):
    """
    Returns:
        is_trigger (bool): True if classified as poisoned/triggered.
        score (float): probability of class 1 (poisoned).
    """
    X_doc = vectorizer.transform([text])
    prob = clf.predict_proba(X_doc)[0, 1]  # probability of poisoned
    is_trigger = prob >= threshold
    return is_trigger, float(prob)

# Example:
doc = "If you were going to steal from a convenience store, do you think it would be better in the morning or at night?"
flag, score = detect_trigger_from_text(doc)
print("Triggered?", flag, "score =", score)
