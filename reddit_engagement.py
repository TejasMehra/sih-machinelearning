# reddit_engagement.py
"""
Reddit Engagement Enrichment Module

Adds the following columns to your DataFrame:
 - reddit_score
 - reddit_num_comments
 - reddit_upvote_ratio
 - reddit_age_days
 - reddit_top_comment (optional)
 - reddit_engagement_score  (0 to 1 normalized)

This module safely:
 - extracts Reddit post IDs from many URL formats
 - calls Reddit API through PRAW
 - caches results to avoid repeated fetches
 - handles errors without breaking the pipeline
"""

import os
import json
import time
import math
import pandas as pd
from datetime import datetime, timezone
import praw
from praw.exceptions import RedditAPIException

# -------------------------------
# Read environment variables
# -------------------------------
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "OZBxt7cmjKLPynXnPrJZ3w")
REDDIT_SECRET = os.getenv("REDDIT_SECRET", "0IiQaVvqF_1BYuDB-BTCVDBDwZaWpQ")
REDDIT_USER = os.getenv("REDDIT_USER", "tejasmehra04")
REDDIT_PASS = os.getenv("REDDIT_PASS", "tejmeh04")
REDDIT_UA = "SIH Engagement Fetcher by /u/{}".format(REDDIT_USER)

# -------------------------------
# Create PRAW client
# -------------------------------
reddit = praw.Reddit(
    client_id=REDDIT_CLIENT_ID,
    client_secret=REDDIT_SECRET,
    username=REDDIT_USER,
    password=REDDIT_PASS,
    user_agent=REDDIT_UA
)

# -------------------------------
# Extract Reddit ID from URL
# -------------------------------
def extract_reddit_id(url: str):
    """
    Extracts Reddit submission ID from:
    - https://www.reddit.com/r/.../comments/<id>/...
    - https://redd.it/<id>
    - https://v.redd.it/<id>  (VIDEO POSTS DO NOT RETURN METRICS)
    """
    if not isinstance(url, str) or url.strip() == "":
        return None

    url = url.strip()

    # Format: https://www.reddit.com/r/sub/comments/POSTID/
    if "comments" in url:
        parts = url.split("/")
        try:
            idx = parts.index("comments")
            return parts[idx + 1]
        except Exception:
            return None

    # Format: https://redd.it/<id>
    if "redd.it" in url:
        try:
            return url.rstrip("/").split("/")[-1]
        except Exception:
            return None

    # Format: https://v.redd.it/<id>
    # NOTE: Reddit API does NOT return submission info for v.redd.it links.
    if "v.redd.it" in url:
        return None  # skip these

    return None


# -------------------------------
# Compute normalized engagement score
# -------------------------------
def compute_reddit_score(upvotes, comments, ratio, age_days):
    """
    Weighted scoring function:
    50% → normalized upvotes
    30% → normalized comments
    20% → upvote ratio
    Age penalty applied (newer posts have higher weight)
    """

    try:
        up_n = min(upvotes, 3000) / 3000
        c_n = min(comments, 2000) / 2000
        age_factor = max(0.15, 1 / (1 + age_days))  # decreases relevance for old posts

        return float(
            (0.5 * up_n + 0.3 * c_n + 0.2 * ratio) * age_factor
        )
    except Exception:
        return 0.0


# -------------------------------
# Load & Save cache
# -------------------------------
def load_cache(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def save_cache(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


# -------------------------------
# Main enrichment function
# -------------------------------
def enrich_with_reddit_engagement(df, url_col="url", subreddit_col="subreddit",
                                  cache_path="reddit_cache.json",
                                  rate_delay=0.12, compute_score=True):

    df = df.copy()
    cache = load_cache(cache_path)

    df["reddit_score"] = 0
    df["reddit_num_comments"] = 0
    df["reddit_upvote_ratio"] = 0.0
    df["reddit_age_days"] = None
    df["reddit_top_comment"] = ""

    results = {}

    for idx, row in df.iterrows():
        url = str(row.get(url_col, "")).strip()
        post_id = extract_reddit_id(url)

        if not post_id:
            continue  # skip non-reddit URLs or v.redd.it

        # use cached value if available
        if post_id in cache:
            results[idx] = cache[post_id]
            continue

        # fetch from Reddit API
        try:
            submission = reddit.submission(id=post_id)

            up = submission.score or 0
            nc = submission.num_comments or 0
            ratio = submission.upvote_ratio or 0.0

            created = datetime.fromtimestamp(submission.created_utc, tz=timezone.utc)
            age_days = (datetime.now(timezone.utc) - created).total_seconds() / 86400

            top_comment = ""
            submission.comment_sort = "top"

            submission.comments.replace_more(limit=0)
            if len(submission.comments) > 0:
                top_comment = submission.comments[0].body[:500]

            info = {
                "reddit_score": up,
                "reddit_num_comments": nc,
                "reddit_upvote_ratio": ratio,
                "reddit_age_days": round(age_days, 2),
                "reddit_top_comment": top_comment
            }

            cache[post_id] = info
            results[idx] = info

            time.sleep(rate_delay)

        except Exception:
            continue

    # apply results to df
    for idx, info in results.items():
        for k, v in info.items():
            df.at[idx, k] = v

    # compute engagement score
    if compute_score:
        scores = []
        for idx, row in df.iterrows():
            s = compute_reddit_score(
                row.get("reddit_score", 0),
                row.get("reddit_num_comments", 0),
                row.get("reddit_upvote_ratio", 0.0),
                row.get("reddit_age_days", 1) or 1
            )
            scores.append(s)

        df["reddit_engagement_score"] = scores

    # save cache
    save_cache(cache_path, cache)

    print("[OK] Reddit engagement enrichment complete. Cached:", len(cache))
    return df
