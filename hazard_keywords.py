# hazard_keywords.py
"""
Hazard-focused keyword extraction + event-type inference.

Adds/returns:
 - keywords_list: short list of keywords relevant to hazards/locations (['tsunami','Bengaluru'])
 - hazard_tags: list of matched hazard categories from a lexicon (['flood','storm'])
 - eventType: one best tag string (first/highest-priority) or 'unknown'

Usage:
    from hazard_keywords import enrich_with_hazard_keywords
    df = enrich_with_hazard_keywords(df, text_col="text")
"""

from typing import List, Optional, Dict
import re
import math
import numpy as np
import pandas as pd
from collections import Counter

# Try to import spaCy; fall back gracefully
try:
    import spacy
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer

# --- Hazard lexicons (extend these) ---
HAZARD_KEYWORDS = {
    "flood": ["flood", "flooded", "flooding", "waterlogging", "inundat", "inundated", "water level", "waterlogged", "overflow"],
    "tsunami": ["tsunami", "tidal wave", "sea surge", "swell surge", "tsunami warning"],
    "cloudburst": ["cloudburst", "cloud burst", "cloudbursting"],
    "storm": ["storm", "cyclone", "cyclonic", "gale", "squall", "thunderstorm", "hurricane"],
    "high_wave": ["high wave", "big waves", "sea waves", "rough seas"],
    "coastal_current": ["coastal current", "rip current", "undertow"],
    "landslide": ["landslide", "mudslide", "slope failure"],
    "water_supply": ["water shortage", "water supply", "contamination", "drinking water"],
    "food": ["food", "fish", "market", "ration", "shortage", "vegetables", "rice", "dairy", "food supply"]
}

# Flatten lexicon into regex per category for fast matching
CATEGORY_REGEX = {}
for cat, toks in HAZARD_KEYWORDS.items():
    # word boundary, case-insensitive; use stems small set
    pattern = r"|".join(re.escape(t) for t in toks)
    CATEGORY_REGEX[cat] = re.compile(pattern, flags=re.I)

# NER labels we care about
NER_KEEP = {"GPE", "LOC", "FAC", "EVENT", "ORG", "PERSON", "NORP"}  # keep GPE/LOC for places

# small text cleaning utility
CLEAN_RE = re.compile(r"[^\w\s\-]+")

def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.replace("\n", " ").strip()
    t = CLEAN_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower()

# Load spaCy model lazily
_spacy_nlp = None
def _load_spacy():
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    if not SPACY_AVAILABLE:
        return None
    try:
        _spacy_nlp = spacy.load("en_core_web_sm")
        return _spacy_nlp
    except Exception:
        # don't fail hard
        _spacy_nlp = None
        return None

def _tfidf_top_terms(corpus: List[str], top_k: int = 8, ngram_range=(1,2), max_features=4000):
    """Return list-of-lists of top tfidf terms per doc (lowercased)."""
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

def _match_hazard_terms(text: str) -> List[str]:
    """Return list of hazard categories that matched text (ordered by lexicon priority)."""
    tags = []
    for cat, regex in CATEGORY_REGEX.items():
        if regex.search(text):
            tags.append(cat)
    return tags

def _extract_spacy_entities_for_doc(nlp, text: str, max_entities=6) -> List[str]:
    """Return unique place/org/event entities prioritized by label and length."""
    if nlp is None or not text:
        return []
    doc = nlp(text)
    ents = []
    for ent in doc.ents:
        if ent.label_ in NER_KEEP:
            ents.append(ent.text.strip())
    # dedupe preserving order
    seen = set()
    out = []
    for e in ents:
        key = e.lower()
        if key not in seen and len(e) > 1:
            out.append(e)
            seen.add(key)
        if len(out) >= max_entities:
            break
    return out

def enrich_with_hazard_keywords(df: pd.DataFrame,
                                text_col: str = "text",
                                max_keywords: int = 6,
                                max_entities: int = 4):
    """
    Add three columns:
      - keywords_list: list[str] (filtered hazard/location keywords)
      - hazard_tags: list[str] (matched hazard categories)
      - eventType: one string (best inferred hazard) or 'unknown'

    Strategy:
      1. Run TF-IDF (corpus) to get candidate high-importance terms per doc.
      2. Run spaCy NER to extract place/entity names (if available).
      3. Match both NER tokens and TF-IDF terms against the hazard lexicon.
      4. Keep place names (GPE/LOC) always (limited by max_entities).
      5. Produce keywords_list as:
         [selected hazard terms (priority), selected place names]
      6. hazard_tags derived from matched hazard terms in text.
      7. eventType = highest-priority hazard if any, else 'unknown'.
    """
    df = df.copy()
    if text_col not in df.columns:
        df[text_col] = ""

    texts = df[text_col].fillna("").astype(str).tolist()
    cleaned_texts = [_clean_text(t) for t in texts]

    # TF-IDF candidates
    tfidf_lists = _tfidf_top_terms(texts, top_k=10, ngram_range=(1,2))

    # spaCy model
    nlp = _load_spacy()

    keywords_lists = []
    hazard_tags_lists = []
    event_types = []

    for idx, text in enumerate(texts):
        text_clean = cleaned_texts[idx]
        tfidf_cands = tfidf_lists[idx] if idx < len(tfidf_lists) else []
        # NER
        entities = []
        if nlp:
            try:
                entities = _extract_spacy_entities_for_doc(nlp, text, max_entities=max_entities)
            except Exception:
                entities = []
        # Normalize candidate pool (lower)
        cand_pool = []
        # Add TF-IDF terms first (they are importance-ranked)
        cand_pool.extend([t.lower() for t in tfidf_cands])
        # Add entities (place names) preserving original case but use lowered keys for matching
        cand_pool.extend([e for e in entities])

        # 1) Find hazard matches in raw text (high recall)
        matched_hazards = _match_hazard_terms(text_clean)  # categories
        # 2) Find specific hazard tokens from candidate pool (e.g., 'tsunami', 'cloudburst')
        matched_specific = []
        for word in cand_pool:
            w = str(word).lower()
            for cat, toks in HAZARD_KEYWORDS.items():
                for tok in toks:
                    if tok in w or w in tok:
                        if cat not in matched_specific:
                            matched_specific.append(cat)
        # Merge tags (preserve order: explicit text matches first, then candidate-based)
        tags = []
        for t in (matched_hazards + matched_specific):
            if t not in tags:
                tags.append(t)
        hazard_tags_lists.append(tags)

        # 3) Build keywords_list: pick up to max_keywords hazard keywords (literal tokens), then place names
        kw_seen = set()
        final_kws = []

        # Add explicit hazard lexicon words found in the text (exact spans)
        for cat in tags:
            # scan HAZARD_KEYWORDS[cat] for tokens present
            for tok in HAZARD_KEYWORDS.get(cat, []):
                if tok in text_clean and tok not in kw_seen:
                    final_kws.append(tok)
                    kw_seen.add(tok)
                if len(final_kws) >= max_keywords:
                    break
            if len(final_kws) >= max_keywords:
                break

        # If none found, try to salvage from tfidf candidates that contain hazard substrings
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

        # 4) Add location/place entity names (entities from spaCy), up to remaining budget
        place_count = 0
        for ent in entities:
            ent_l = ent.strip()
            if not ent_l:
                continue
            # avoid adding tiny tokens or tokens already in keywords
            if len(ent_l) < 2:
                continue
            key = ent_l.lower()
            if key in kw_seen:
                continue
            final_kws.append(ent_l)
            kw_seen.add(key)
            place_count += 1
            if len(final_kws) >= max_keywords:
                break

        # 5) Final fallback: include some top tfidf terms (non-hazard) if still empty
        if not final_kws:
            for t in tfidf_cands:
                if t not in kw_seen:
                    final_kws.append(t)
                    kw_seen.add(t)
                if len(final_kws) >= max_keywords:
                    break

        # sanitize keywords (strip, lower/normalize as needed). We'll store mixed-case place names as-is.
        # For hazard words, keep lower-case canonical token.
        sanitized = []
        for k in final_kws:
            if not isinstance(k, str):
                continue
            kstr = k.strip()
            # keep place names in original casing if they appear in entities list
            if any(kstr.lower() == e.lower() for e in entities):
                sanitized.append(kstr)
            else:
                sanitized.append(kstr.lower())
        # dedupe preserving order
        deduped = []
        seen = set()
        for s in sanitized:
            key = s.lower()
            if key not in seen:
                deduped.append(s)
                seen.add(key)
        # attach results
        keywords_lists.append(deduped[:max_keywords])
        # eventType: select highest priority tag if exists, else 'unknown'
        eventType = tags[0] if tags else "unknown"
        event_types.append(eventType)

    # Write back to DataFrame
    df["keywords_list"] = keywords_lists
    df["keywords"] = df["keywords_list"].apply(lambda xs: ", ".join(xs) if xs else "")
    df["hazard_tags"] = hazard_tags_lists
    df["eventType"] = event_types

    return df

# Quick demo if run directly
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
