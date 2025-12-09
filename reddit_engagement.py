# reddit_engagement.py
"""
Simple reddit engagement enrichment utility.

- enrich_reddit_engagement(df) will add/update:
  reddit_score, reddit_num_comments, reddit_upvote_ratio, reddit_engagement_score
Cache stored in reddit_engagement_cache.json to reduce API calls.
"""
import os
import json
import time
import praw
import pandas as pd

from datetime import datetime, timezone

# PRAW from env (same defaults as scraper)
reddit = praw.Reddit(
    client_id=os.getenv("REDDIT_CLIENT_ID", "OZBxt7cmjKLPynXnPrJZ3w"),
    client_secret=os.getenv("REDDIT_CLIENT_SECRET", "0IiQaVvqF_1BYuDB-BTCVDBDwZaWpQ"),
    username=os.getenv("REDDIT_USERNAME", "tejasmehra04"),
    password=os.getenv("REDDIT_PASSWORD", "tejmeh04"),
    user_agent=os.getenv("REDDIT_USER_AGENT", "SIHFloodScraper by /u/tejasmehra04"),
    check_for_async=False
)

CACHE_PATH = "reddit_engagement_cache.json"
FETCH_DELAY = 0.08

def _load_cache():
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def _save_cache(cache):
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def _compute_score(score, num_comments, upvote_ratio):
    # tunable formula: score + 2*comments + 10*upvote_ratio
    try:
        a = float(score) if score is not None else 0.0
        b = float(num_comments) if num_comments is not None else 0.0
        c = float(upvote_ratio) if upvote_ratio is not None else 0.0
        return a + (b * 2.0) + (c * 10.0)
    except Exception:
        return 0.0

def enrich_reddit_engagement(df: pd.DataFrame, reddit_id_col="reddit_id"):
    df = df.copy()
    cache = _load_cache()
    enriched_rows = 0

    # ensure columns exist
    for c in ("reddit_score", "reddit_num_comments", "reddit_upvote_ratio", "reddit_engagement_score"):
        if c not in df.columns:
            df[c] = None

    for i, rid in enumerate(df[reddit_id_col].fillna("").astype(str)):
        if not rid or rid.lower() == "nan":
            # leave as None
            continue
        if rid in cache:
            data = cache[rid]
        else:
            data = {"score": None, "num_comments": None, "upvote_ratio": None}
            try:
                submission = reddit.submission(id=rid)
                # fetch minimal fields
                data["score"] = getattr(submission, "score", None) or 0
                data["num_comments"] = getattr(submission, "num_comments", None) or 0
                data["upvote_ratio"] = getattr(submission, "upvote_ratio", None) or 0.0
            except Exception:
                data = {"score": None, "num_comments": None, "upvote_ratio": None}
            cache[rid] = data
            time.sleep(FETCH_DELAY)

        score = data.get("score", None)
        num_comments = data.get("num_comments", None)
        upvote_ratio = data.get("upvote_ratio", None)
        df.at[i, "reddit_score"] = score
        df.at[i, "reddit_num_comments"] = num_comments
        df.at[i, "reddit_upvote_ratio"] = upvote_ratio
        df.at[i, "reddit_engagement_score"] = _compute_score(score, num_comments, upvote_ratio)
        enriched_rows += 1

    _save_cache(cache)
    return df

if __name__ == "__main__":
    # quick local smoke test
    df = pd.DataFrame({
        "reddit_id": ["", ""]
    })
    print(enrich_reddit_engagement(df).to_csv(index=False))
