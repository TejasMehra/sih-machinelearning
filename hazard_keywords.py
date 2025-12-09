# hazard_keywords.py
"""
Hazard-focused keyword extraction + event-type inference.

Adds columns:
 - keywords_list: list[str]
 - keywords: comma-separated str
 - hazard_tags: list[str]
 - eventType: single best inferred hazard (or 'unknown')
"""
from typing import List
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Hazard lexicon
HAZARD_KEYWORDS = {
    "flood": ["flood", "flooded", "flooding", "waterlogging", "inundat", "inundated", "water level", "waterlogged", "overflow"],
    "tsunami": ["tsunami", "tidal wave", "sea surge", "swell surge", "tsunami warning"],
    "cloudburst": ["cloudburst", "cloud burst", "cloudbursting"],
    "storm": ["storm", "cyclone", "cyclonic", "gale", "squall", "thunderstorm", "hurricane"],
    "high_wave": ["high wave", "big waves", "sea waves", "rough seas"],
    "coastal_current": ["coastal current", "rip current", "undertow"],
    "earthquake": ["earthquake", "quake", "tremor"],
    "landslide": ["landslide", "mudslide", "slope failure"],
    "water_supply": ["water shortage", "water supply", "contamination", "drinking water"],
    "food": ["food", "fish", "market", "ration", "shortage", "vegetables", "rice", "dairy", "food supply"]
}

CATEGORY_REGEX = {}
for cat, toks in HAZARD_KEYWORDS.items():
    pattern = r"|".join(re.escape(t) for t in toks)
    CATEGORY_REGEX[cat] = re.compile(pattern, flags=re.I)

CLEAN_RE = re.compile(r"[^\w\s\-]+")

def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.replace("\n", " ").strip()
    t = CLEAN_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower()

def _tfidf_top_terms(corpus: List[str], top_k: int = 8, ngram_range=(1,2), max_features=4000):
    corpus_clean = [_clean_text(c) for c in corpus]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features, ngram_range=ngram_range)
        X = vectorizer.fit_transform(corpus_clean)
    except Exception:
        return [[] for _ in corpus]
    feature_names = vectorizer.get_feature_names_out()
    results = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        if not row.any():
            results.append([])
            continue
        top_idx = np.argsort(row)[::-1][:top_k]
        terms = [feature_names[j] for j in top_idx if row[j] > 0]
        results.append([t.lower() for t in terms])
    return results

def _match_hazard_terms(text: str):
    tags = []
    for cat, regex in CATEGORY_REGEX.items():
        if regex.search(text):
            tags.append(cat)
    return tags

def enrich_with_hazard_keywords(df: pd.DataFrame, text_col: str = "text", max_keywords: int = 6):
    df = df.copy()
    if text_col not in df.columns:
        df[text_col] = ""
    texts = df[text_col].fillna("").astype(str).tolist()
    cleaned_texts = [_clean_text(t) for t in texts]
    tfidf_lists = _tfidf_top_terms(texts, top_k=10, ngram_range=(1,2))

    keywords_lists = []
    hazard_tags_lists = []
    event_types = []

    for idx, text in enumerate(texts):
        text_clean = cleaned_texts[idx]
        tfidf_cands = tfidf_lists[idx] if idx < len(tfidf_lists) else []

        # 1) explicit hazard matches
        matched_hazards = _match_hazard_terms(text_clean)

        # 2) candidate-based matched specific hazard categories
        matched_specific = []
        for word in tfidf_cands:
            w = str(word).lower()
            for cat, toks in HAZARD_KEYWORDS.items():
                for tok in toks:
                    if tok in w or w in tok:
                        if cat not in matched_specific:
                            matched_specific.append(cat)

        tags = []
        for t in (matched_hazards + matched_specific):
            if t not in tags:
                tags.append(t)
        hazard_tags_lists.append(tags)

        # Build keywords_list
        kw_seen = set()
        final_kws = []

        # Add explicit hazard lexicon tokens found in the text
        for cat in tags:
            for tok in HAZARD_KEYWORDS.get(cat, []):
                if tok in text_clean and tok not in kw_seen:
                    final_kws.append(tok)
                    kw_seen.add(tok)
                if len(final_kws) >= max_keywords:
                    break
            if len(final_kws) >= max_keywords:
                break

        # Salvage from tfidf candidates if not enough
        if len(final_kws) < max_keywords:
            for cand in tfidf_cands:
                c = cand.lower()
                for cat, toks in HAZARD_KEYWORDS.items():
                    if any(tok in c or c in tok for tok in toks):
                        if c not in kw_seen:
                            final_kws.append(c)
                            kw_seen.add(c)
                if len(final_kws) >= max_keywords:
                    break

        # Fallback: top tfidf if nothing else
        if not final_kws:
            for t in tfidf_cands:
                if t not in kw_seen:
                    final_kws.append(t)
                    kw_seen.add(t)
                if len(final_kws) >= max_keywords:
                    break

        sanitized = []
        for k in final_kws:
            if not isinstance(k, str):
                continue
            kstr = k.strip()
            sanitized.append(kstr.lower())
        deduped = []
        seen = set()
        for s in sanitized:
            key = s.lower()
            if key not in seen:
                deduped.append(s)
                seen.add(key)

        keywords_lists.append(deduped[:max_keywords])
        eventType = tags[0] if tags else "unknown"
        event_types.append(eventType)

    df["keywords_list"] = keywords_lists
    df["keywords"] = df["keywords_list"].apply(lambda xs: ", ".join(xs) if xs else "")
    df["hazard_tags"] = hazard_tags_lists
    df["eventType"] = event_types
    return df

if __name__ == "__main__":
    sample = [
        "Tsunami warning issued — big swell expected near Chennai coast. Fishermen told to stay ashore.",
        "Market closed, no rice and vegetables available in the coastal town after flooding.",
        "Cloudburst reported in Nalgonda near NMREC campus; waterlogged roads.",
        "Heavy rainfall caused river overflow, dozens of houses inundated."
    ]
    df_demo = pd.DataFrame({"text": sample})
    out = enrich_with_hazard_keywords(df_demo)
    print(out[["text", "keywords_list", "hazard_tags", "eventType"]].to_dict(orient="records"))
