# scraper.py
"""
Reddit scraper for SIH pipeline.

- Searches each subreddit for KEYWORDS over the past week.
- Returns a DataFrame with columns:
    date, subreddit, country, text, url, reddit_id,
    reddit_score, reddit_num_comments, reddit_upvote_ratio,
    reddit_is_gallery, reddit_is_video, reddit_created_utc,
    reddit_top_comment
- Dedupes by reddit_id.
- Default: limit_per_sub=200, time_filter='week'
"""

import praw
import pandas as pd
from datetime import datetime, timezone, timedelta
import time
import os

# ---------- PRAW Reddit credentials ----------
reddit = praw.Reddit(
    client_id=os.getenv("REDDIT_CLIENT_ID", "OZBxt7cmjKLPynXnPrJZ3w"),
    client_secret=os.getenv("REDDIT_CLIENT_SECRET", "0IiQaVvqF_1BYuDB-BTCVDBDwZaWpQ"),
    username=os.getenv("REDDIT_USERNAME", "tejasmehra04"),
    password=os.getenv("REDDIT_PASSWORD", "tejmeh04"),
    user_agent=os.getenv("REDDIT_USER_AGENT", "SIHFloodScraper by /u/tejasmehra04"),
    check_for_async=False
)

# ---------- Config ----------
# Core keywords (shared)
KEYWORDS = ["flood", "flooding", "waterlogging", "rain", "storm", "cyclone", "tsunami", "earthquake", "cloudburst"]

# India-focused subreddits (unchanged but cleaned)
INDIA_SUBREDDITS = [
    "inIndiannews", "indianews", "Kerala", "Mumbai", "india_tourism",
    "Bangalore", "Chennai", "IndiaTodayLIVE", "IndiaWeather"
]

# Japan-focused subreddits (English-language communities)
JAPAN_SUBREDDITS = [
    "japan", "japannews", "Tokyo", "Osaka", "JapanTravel"  # worldnews will be filtered by keyword
]

# Merge into SUBREDDITS scanned
SUBREDDITS = list(dict.fromkeys(INDIA_SUBREDDITS + JAPAN_SUBREDDITS))

# Increase posts per subreddit (keep high) and use week timeframe
DEFAULT_LIMIT_PER_SUB = 200
TIME_FILTER = "week"  # 'day', 'week', 'month', 'year', 'all' -> set to 'week' per request

# If True, try to fetch the top comment text for each submission (can slow things)
FETCH_TOP_COMMENT = True
TOP_COMMENT_MAX_CHARS = 500

# Small delay between comment fetches to be polite (seconds)
COMMENT_FETCH_DELAY = 0.08

def _country_for_subreddit(sub):
    """Return 'India' or 'Japan' or 'unknown' based on subreddit name lists."""
    name = sub.lower()
    if name in (s.lower() for s in INDIA_SUBREDDITS):
        return "India"
    if name in (s.lower() for s in JAPAN_SUBREDDITS):
        return "Japan"
    # heuristic: if subreddit name contains 'japan' etc.
    if "japan" in name or "tokyo" in name or "osaka" in name:
        return "Japan"
    # else default to India if in original India list strings
    for s in INDIA_SUBREDDITS:
        if s.lower() in name:
            return "India"
    return "unknown"

def scrape_posts(limit_per_sub=DEFAULT_LIMIT_PER_SUB, fetch_top_comment=FETCH_TOP_COMMENT):
    """
    Scrape posts from SUBREDDITS for KEYWORDS over TIME_FILTER.
    Returns a pandas DataFrame.
    """
    one_week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    seen_ids = set()
    posts = []

    for sub in SUBREDDITS:
        try:
            subreddit = reddit.subreddit(sub)
        except Exception as e:
            print(f"[WARN] could not open subreddit {sub}: {e}")
            continue

        country_hint = _country_for_subreddit(sub)

        for keyword in KEYWORDS:
            try:
                # search returns Submission objects
                for post in subreddit.search(keyword, sort="new", time_filter=TIME_FILTER, limit=limit_per_sub):
                    # dedupe by id
                    pid = getattr(post, "id", None)
                    if not pid:
                        continue
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)

                    # post time in UTC
                    try:
                        post_time = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                    except Exception:
                        post_time = None

                    # text: combine title + selftext (selftext may be empty)
                    title = getattr(post, "title", "") or ""
                    selftext = getattr(post, "selftext", "") or ""
                    text_combined = (title + " " + selftext).strip()

                    # url field (original URL or media link)
                    url = getattr(post, "url", "") or ""

                    # engagement fields
                    score = getattr(post, "score", None)
                    num_comments = getattr(post, "num_comments", None)
                    upvote_ratio = getattr(post, "upvote_ratio", None)
                    is_gallery = getattr(post, "is_gallery", False)
                    is_video = getattr(post, "is_video", False)

                    top_comment_text = None
                    if fetch_top_comment:
                        # try to fetch top-level comments safely
                        try:
                            post.comments.replace_more(limit=0)
                            comments = post.comments.list()
                            if comments:
                                # pick highest-score top-level comment
                                top = max(comments, key=lambda c: getattr(c, "score", 0))
                                top_comment_text = getattr(top, "body", None)
                                if top_comment_text:
                                    top_comment_text = top_comment_text[:TOP_COMMENT_MAX_CHARS]
                        except Exception:
                            top_comment_text = None
                        # polite delay
                        time.sleep(COMMENT_FETCH_DELAY)

                    posts.append({
                        "date": post_time,
                        "subreddit": sub,
                        "country": country_hint,
                        "text": text_combined,
                        "url": url,
                        "reddit_id": pid,
                        "reddit_score": score,
                        "reddit_num_comments": num_comments,
                        "reddit_upvote_ratio": upvote_ratio,
                        "reddit_is_gallery": bool(is_gallery),
                        "reddit_is_video": bool(is_video),
                        "reddit_created_utc": getattr(post, "created_utc", None),
                        "reddit_top_comment": top_comment_text
                    })
            except Exception as e:
                print(f"[WARN] search error for subreddit={sub} keyword={keyword}: {e}")
                # continue to next keyword/subreddit

    # Force correct columns (even if posts empty)
    columns = [
        "date", "subreddit", "country", "text", "url", "reddit_id",
        "reddit_score", "reddit_num_comments", "reddit_upvote_ratio",
        "reddit_is_gallery", "reddit_is_video", "reddit_created_utc",
        "reddit_top_comment"
    ]
    df = pd.DataFrame(posts, columns=columns)

    # Optional: convert date column to ISO (string) for consistent CSV storage
    if not df.empty and df["date"].notnull().any():
        df["date"] = df["date"].apply(lambda x: x.isoformat() if pd.notnull(x) else None)

    return df


if __name__ == "__main__":
    df = scrape_posts(limit_per_sub=DEFAULT_LIMIT_PER_SUB, fetch_top_comment=FETCH_TOP_COMMENT)
    df.to_csv("reddit_posts.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Wrote {len(df)} rows to reddit_posts.csv")
