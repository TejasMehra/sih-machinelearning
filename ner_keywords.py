# ner_keywords.py
"""
NER + TF-IDF based keyword extraction for short social posts.

Functions:
 - enrich_with_keywords(df, text_col='text', n_entities=5, n_keywords=5)
    Adds two columns to the DataFrame:
      - 'entities' : list of named entity strings (if language is English and spacy loaded)
      - 'keywords' : list of top keyword phrases (entities + tf-idf top terms)

Behavior:
 - For English texts, uses spaCy en_core_web_sm NER + noun_chunks.
 - For non-English texts (detected by langdetect), falls back to TF-IDF top terms.
 - Robust: will not fail the pipeline if spaCy or langdetect is missing; returns TF-IDF keywords then.
"""

from typing import List, Optional
import os
import re
import math
import numpy as np
import pandas as pd

# try imports; fall back gracefully
try:
    import spacy
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False

try:
    from langdetect import detect
    LANGDETECT_AVAILABLE = True
except Exception:
    LANGDETECT_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter, defaultdict

# Load spaCy english model lazily
_spacy_nlp = None
def _load_spacy_model():
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    if not SPACY_AVAILABLE:
        return None
    try:
        _spacy_nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger"])
        # we need entity recognizer only; enable parser for noun_chunks if required
        # sometimes noun_chunks require tagger & parser, so load minimal but safe:
        _spacy_nlp = spacy.load("en_core_web_sm")
        return _spacy_nlp
    except Exception:
        try:
            # attempt direct load without disable
            _spacy_nlp = spacy.load("en_core_web_sm")
            return _spacy_nlp
        except Exception:
            _spacy_nlp = None
            return None

# Preprocessing: clean text, keep meaningful tokens
TOKEN_CLEAN_RE = re.compile(r"[^\w\s\-]+")

def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # replace newlines and weird chars
    t = text.replace("\n", " ").strip()
    # remove emojis and punctuation (but keep -)
    t = TOKEN_CLEAN_RE.sub(" ", t)
    # collapse spaces
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def _detect_language_safe(text: str) -> Optional[str]:
    if not LANGDETECT_AVAILABLE:
        return None
    try:
        if not text or not text.strip():
            return None
        # langdetect needs some characters; short texts may fail
        lang = detect(text)
        return lang
    except Exception:
        return None

def _extract_spacy_entities(nlp, text: str, top_n: int = 5) -> List[str]:
    """
    Run spaCy NER and noun chunk extraction.
    Returns top_n unique entity/nounchunk strings ordered by frequency/importance.
    """
    if nlp is None or not text:
        return []
    doc = nlp(text)
    ents = [e.text.strip() for e in doc.ents if e.text.strip()]
    # noun chunks (phrases)
    noun_chunks = [nc.text.strip() for nc in doc.noun_chunks if nc.text.strip()]
    # combine and score by frequency and length (prefer longer phrases)
    all_candidates = ents + noun_chunks
    # normalize lower but keep original casing in output by counting lower forms
    counts = Counter([c.lower() for c in all_candidates if len(c) > 1])
    # pick top_n by count
    top = [c for c, _ in counts.most_common(top_n)]
    # map back to original forms: choose first matching candidate with case
    result = []
    lowered_to_original = {}
    for cand in all_candidates:
        key = cand.lower()
        if key not in lowered_to_original:
            lowered_to_original[key] = cand
    for k in top:
        orig = lowered_to_original.get(k, k)
        result.append(orig)
    return result

def _extract_tfidf_keywords(corpus: List[str], top_k: int = 5, ngram_range=(1,2), max_features=5000) -> List[List[str]]:
    """
    Compute TF-IDF across corpus and return top_k terms per document as lists.
    Returns list-of-lists aligned with corpus order.
    """
    # Clean corpus
    corpus_clean = [_clean_text(c) for c in corpus]
    # create vectorizer
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, max_features=max_features, stop_words="english")
    try:
        X = vectorizer.fit_transform(corpus_clean)
    except Exception:
        # fallback: return empty lists
        return [[] for _ in corpus]
    feature_names = vectorizer.get_feature_names_out()
    results = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        if not row.any():
            results.append([])
            continue
        # get top_k indices
        top_indices = np.argsort(row)[::-1][:top_k]
        terms = []
        for idx in top_indices:
            if row[idx] <= 0:
                continue
            terms.append(feature_names[idx])
        results.append(terms)
    return results

def enrich_with_keywords(df: pd.DataFrame,
                         text_col: str = "text",
                         n_entities: int = 5,
                         n_keywords: int = 5,
                         ngram_range=(1,2),
                         max_features=5000) -> pd.DataFrame:
    """
    Adds 'entities' and 'keywords' columns to df.
     - entities: list of entity phrases (from spaCy) if English detected and spaCy available
     - keywords: combined list = entities (first) + top TF-IDF terms (then deduped)
    """
    df = df.copy()
    if text_col not in df.columns:
        df[text_col] = ""

    texts = df[text_col].fillna("").astype(str).tolist()

    # prepare tfidf keywords for whole corpus (used for both English and non-English fallback)
    tfidf_lists = _extract_tfidf_keywords(texts, top_k=n_keywords, ngram_range=ngram_range, max_features=max_features)

    nlp = _load_spacy_model() if SPACY_AVAILABLE else None
    use_spacy = nlp is not None

    entities_col = []
    keywords_col = []

    # For speed, detect language per doc and only run spacy for en
    for i, text in enumerate(texts):
        lang = _detect_language_safe(text) if LANGDETECT_AVAILABLE else None
        is_english = (lang == "en") if lang else None
        entities = []
        if use_spacy and (is_english is None or is_english):
            try:
                entities = _extract_spacy_entities(nlp, text, top_n=n_entities)
            except Exception:
                entities = []
        else:
            entities = []

        # tfidf keywords for this doc
        tfidf_terms = tfidf_lists[i] if i < len(tfidf_lists) else []

        # Combine: entities first (higher priority) then tfidf terms
        combined = []
        seen = set()
        for e in entities:
            key = e.lower()
            if key not in seen:
                combined.append(e)
                seen.add(key)
        for t in tfidf_terms:
            key = t.lower()
            if key not in seen:
                combined.append(t)
                seen.add(key)
            if len(combined) >= (n_entities + n_keywords):
                break

        entities_col.append(entities)
        keywords_col.append(combined[: (n_entities + n_keywords)])

    df["entities"] = entities_col
    df["keywords"] = keywords_col
    return df

# small demo / test if run directly
if __name__ == "__main__":
    sample = [
        "Heavy rain across Ghatkesar near NMREC — Korremula underpass submerged, commuters stranded.",
        "IMD issues cyclone alert for Bay of Bengal; fishermen advised to stay ashore.",
        "Photos: Chennai stormwater drain overflowed at Anna Nagar causing road closures."
    ]
    demo_df = pd.DataFrame({"text": sample})
    out = enrich_with_keywords(demo_df)
    print(out[["text", "entities", "keywords"]].to_dict(orient="records"))
