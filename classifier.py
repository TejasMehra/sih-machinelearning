# classifier.py
import joblib
from typing import List, Union

class IndianFloodClassifier:
    def __init__(self):
        # Load trained TF-IDF vectorizer and LogisticRegression model
        self.vectorizer, self.clf = joblib.load("flood_classifier.pkl")

    def _ensure_list(self, text: Union[str, List[str]]) -> List[str]:
        # If a single string is passed → wrap in list
        if isinstance(text, str):
            return [text]
        # If a list/iterable is passed → convert all items to string
        return [str(t) for t in text]

    def predict(self, text: Union[str, List[str]]):
        texts = self._ensure_list(text)
        X = self.vectorizer.transform(texts)
        preds = self.clf.predict(X)
        # If input was a single string → return single int
        if isinstance(text, str):
            return int(preds[0])
        return [int(p) for p in preds]

    def predict_proba(self, text: Union[str, List[str]]):
        texts = self._ensure_list(text)
        X = self.vectorizer.transform(texts)
        probs = self.clf.predict_proba(X)[:, 1]  # probability of "flood"

        # Single string → return single probability
        if isinstance(text, str):
            return float(probs[0])
        return [float(p) for p in probs]
