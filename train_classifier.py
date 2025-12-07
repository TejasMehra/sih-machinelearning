import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Load labeled dataset
df = pd.read_csv("flood_dataset.csv")  # columns: text,label

# TF-IDF vectorization
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
X_vec = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train a lightweight classifier
clf = LogisticRegression(max_iter=500)
clf.fit(X_vec, y)

# Save model and vectorizer
joblib.dump((vectorizer, clf), "flood_classifier.pkl")
print("Model trained and saved to flood_classifier.pkl")
