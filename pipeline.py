# pipeline.py
"""
Robust pipeline that scrapes, classifies, geocodes, enriches (reddit + optional YouTube),
computes engagement, saves CSV, and upserts into MongoDB.

Fixes:
 - removes duplicate columns
 - converts pandas datetime / NaT to ISO strings (or None) to avoid Mongo serialization errors
 - converts numpy types to native Python types before upsert
"""

import os
import time
import math
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from pymongo import MongoClient

# local modules (must exist in project)
from scraper import scrape_posts
from classifier import IndianFloodClassifier
from geolocation import geocode_dataframe
from reddit_engagement import enrich_with_reddit_engagement

# Optional YouTube handling
try:
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    YT_API_AVAILABLE = True
except Exception:
    YT_API_AVAILABLE = False

# ---------------------
# Config (env overrides)
# ---------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb+srv://suryansh:GWkKOheUB1gPTJLR@natours.umlxclk.mongodb.net/Users?retryWrites=true&w=majority&appName=SIH")
DB_NAME = os.getenv("DB_NAME", "Users")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "Social_Media_Analysis")

LIMIT_PER_SUB = int(os.getenv("LIMIT_PER_SUB", "200"))
FETCH_TOP_COMMENT = os.getenv("FETCH_TOP_COMMENT", "false").lower() in ("1", "true", "yes")

REDDIT_CACHE = os.getenv("REDDIT_CACHE", "reddit_cache.json")
REDDIT_RATE_DELAY = float(os.getenv("REDDIT_RATE_DELAY", "0.12"))

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", None)
YT_SERVICE = None
if YOUTUBE_API_KEY and YT_API_AVAILABLE:
    try:
        YT_SERVICE = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    except Exception:
        YT_SERVICE = None

PROCESSED_CSV = os.getenv("PROCESSED_CSV", "processed_posts_with_engagement.csv")

# flood keywords
FLOOD_KEYWORDS = [
    "flood", "flooded", "flooding", "rain", "rainfall", "monsoon",
    "waterlogging", "dam", "overflow", "river", "inundated", "cyclone",
    "deluge", "storm", "cloudburst", "swell", "surge", "tsunami", "high tide"
]

# ---------------------
# Utilities
# ---------------------
def is_flood_related(text: str) -> bool:
    if text is None:
        return False
    tl = str(text).lower()
    return any(k in tl for k in FLOOD_KEYWORDS)

def safe_to_datetime(val):
    if pd.isna(val):
        return pd.NaT
    if isinstance(val, datetime):
        return val
    try:
        # parse string
        return pd.to_datetime(val, utc=True)
    except Exception:
        try:
            return datetime.fromtimestamp(float(val), tz=timezone.utc)
        except Exception:
            return pd.NaT

# youtube helpers
def extract_youtube_id_from_url(url: str):
    if not isinstance(url, str) or not url:
        return None
    from urllib.parse import urlparse, parse_qs
    parsed = urlparse(url)
    if parsed.netloc and ("youtube.com" in parsed.netloc or "youtu.be" in parsed.netloc):
        q = parse_qs(parsed.query).get("v")
        if q:
            return q[0]
        path = parsed.path.strip("/")
        if path:
            return path.split("/")[-1]
    return None

def fetch_youtube_metrics(video_id: str):
    if not video_id or YT_SERVICE is None:
        return {}
    try:
        resp = YT_SERVICE.videos().list(part="statistics", id=video_id).execute()
        items = resp.get("items", [])
        if not items:
            return {}
        stats = items[0].get("statistics", {})
        return {
            "yt_view_count": int(stats.get("viewCount", 0)),
            "yt_like_count": int(stats.get("likeCount", 0)) if stats.get("likeCount") is not None else 0,
            "yt_comment_count": int(stats.get("commentCount", 0)) if stats.get("commentCount") is not None else 0
        }
    except Exception:
        return {}

def compute_combined_engagement(df: pd.DataFrame):
    df = df.copy()
    if "reddit_engagement_score" not in df.columns:
        df["reddit_engagement_score"] = 0.0
    for c in ["yt_view_count", "yt_like_count", "yt_comment_count"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    def norm_p95(series):
        p95 = series.quantile(0.95)
        if p95 <= 0:
            p95 = series.max() if series.max() > 0 else 1.0
        return series.clip(upper=p95) / float(p95)

    df["n_yt_views"] = norm_p95(df["yt_view_count"])
    df["n_yt_likes"] = norm_p95(df["yt_like_count"])
    df["n_yt_comments"] = norm_p95(df["yt_comment_count"])
    df["yt_base"] = 0.5 * df["n_yt_views"] + 0.3 * df["n_yt_likes"] + 0.2 * df["n_yt_comments"]
    df["engagement_score_raw"] = 0.6 * df["reddit_engagement_score"].fillna(0) + 0.4 * df["yt_base"].fillna(0)
    p95 = df["engagement_score_raw"].quantile(0.95)
    if p95 <= 0:
        p95 = df["engagement_score_raw"].max() if df["engagement_score_raw"].max() > 0 else 1.0
    df["engagement_score"] = (df["engagement_score_raw"].clip(upper=p95) / float(p95)).fillna(0.0)
    return df

# ---------------------
# Main pipeline
# ---------------------
def run_pipeline(limit_per_sub=LIMIT_PER_SUB, fetch_top_comment=FETCH_TOP_COMMENT):
    print("[PIPELINE] Starting scrape...")
    df = scrape_posts(limit_per_sub=limit_per_sub, fetch_top_comment=fetch_top_comment)
    print(f"[PIPELINE] Scraped {len(df)} rows")

    if df.empty:
        print("[PIPELINE] No posts scraped. Exiting.")
        return

    # remove completely duplicated column names (keep first occurrence)
    if df.columns.duplicated().any():
        print("[PIPELINE] Warning: duplicate column names detected — removing duplicates (keeping first occurrence).")
        df = df.loc[:, ~df.columns.duplicated()]

    # normalize date column
    if "date" in df.columns:
        df["date_parsed"] = df["date"].apply(safe_to_datetime)
        df["date_parsed"] = pd.to_datetime(df["date_parsed"], utc=True, errors="coerce")
    else:
        df["date_parsed"] = pd.NaT

    # dedupe (prefer reddit_id)
    if "reddit_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["reddit_id"])
        print(f"[PIPELINE] Deduped by reddit_id: {before} -> {len(df)}")
    else:
        before = len(df)
        df = df.drop_duplicates(subset=["url", "text"])
        print(f"[PIPELINE] Deduped by url+text: {before} -> {len(df)}")

    # ensure text exists
    if "text" not in df.columns:
        df["text"] = df.get("title", "") + " " + df.get("selftext", "")
        df["text"] = df["text"].fillna("")

    # classification
    print("[PIPELINE] Loading classifier...")
    clf = IndianFloodClassifier()
    texts = df["text"].fillna("").astype(str).tolist()
    preds = []
    for t in texts:
        try:
            preds.append(clf.predict(t))
        except Exception as e:
            print(f"[PIPELINE] Classifier error on sample: {e}")
            preds.append(0)
    df["flood_label"] = preds

    # filter by classifier + keywords
    pre_filter = len(df)
    df = df[(df["flood_label"] == 1) & (df["text"].apply(is_flood_related))]
    post_filter = len(df)
    print(f"[PIPELINE] Filtered by classifier+keyword: {pre_filter} -> {post_filter}")

    if df.empty:
        print("[PIPELINE] No flood posts after filter. Exiting.")
        return

    # geocode
    print("[PIPELINE] Geocoding...")
    try:
        df = geocode_dataframe(df, column="text")
        if "lat" not in df.columns:
            df["lat"] = np.nan
        if "lon" not in df.columns:
            df["lon"] = np.nan
    except Exception as e:
        print(f"[PIPELINE] Geocoding failed: {e}")
        if "lat" not in df.columns: df["lat"] = np.nan
        if "lon" not in df.columns: df["lon"] = np.nan

    # reddit enrichment (cached)
    print("[PIPELINE] Enriching reddit engagement (cached)...")
    try:
        df = enrich_with_reddit_engagement(df,
                                          url_col="url",
                                          subreddit_col="subreddit",
                                          cache_path=REDDIT_CACHE,
                                          rate_delay=REDDIT_RATE_DELAY,
                                          compute_score=True)
    except Exception as e:
        print(f"[PIPELINE] Reddit enrichment failed: {e}")
        for c in ["reddit_engagement_score", "reddit_score", "reddit_num_comments", "reddit_upvote_ratio", "reddit_age_days"]:
            if c not in df.columns:
                df[c] = 0.0

    # youtube enrichment (best-effort)
    if YT_SERVICE is not None:
        print("[PIPELINE] Enriching YouTube metrics...")
        for i, row in df.iterrows():
            url = str(row.get("url", "") or "")
            vid = extract_youtube_id_from_url(url)
            if vid:
                try:
                    metrics = fetch_youtube_metrics(vid)
                    for k, v in metrics.items():
                        df.at[i, k] = v
                    time.sleep(0.05)
                except Exception:
                    pass
    else:
        for c in ["yt_view_count", "yt_like_count", "yt_comment_count"]:
            if c not in df.columns:
                df[c] = 0

    # combined engagement
    print("[PIPELINE] Computing combined engagement score...")
    df = compute_combined_engagement(df)

    # rename date_parsed -> date (ISO strings will be applied before upsert)
    if "date_parsed" in df.columns:
        df = df.rename(columns={"date_parsed": "date"})

    # Save CSV
    print(f"[PIPELINE] Saving CSV to {PROCESSED_CSV} ...")
    df.to_csv(PROCESSED_CSV, index=False, encoding="utf-8-sig")
    print(f"[PIPELINE] Saved {len(df)} rows to {PROCESSED_CSV}")

    # Prepare records: convert datetimes to ISO strings, NaT -> None, numpy -> native
    print("[PIPELINE] Preparing records for Mongo upsert...")
    df2 = df.copy()

    # convert all datetime-like columns to ISO strings
    for col in df2.columns:
        if pd.api.types.is_datetime64_any_dtype(df2[col]) or pd.api.types.is_datetime64tz_dtype(df2[col]):
            df2[col] = df2[col].apply(lambda x: x.isoformat() if pd.notna(x) else None)

    # Some date fields might be object strings; try parsing and normalizing
    # Also ensure we don't leave pandas NaT in any object column
    for col in df2.columns:
        # replace pandas NaT / NaN with None
        df2[col] = df2[col].where(pd.notnull(df2[col]), None)

    # ensure no duplicate column names (again)
    if df2.columns.duplicated().any():
        df2 = df2.loc[:, ~df2.columns.duplicated()]

    # Convert numpy types to native python types in records
    records = []
    for rec in df2.to_dict(orient="records"):
        clean = {}
        for k, v in rec.items():
            # numpy types (int64, float64, etc.) -> convert to Python types
            if isinstance(v, (np.generic,)):
                v = np.asscalar(v) if hasattr(np, "asscalar") else v.item()
            clean[k] = v
        records.append(clean)

    # Upsert into MongoDB
    print("[PIPELINE] Upserting into MongoDB...")
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    coll = db[COLLECTION_NAME]

    upserted = 0
    for rec in records:
        # build filter: reddit_id > url > text+date
        if rec.get("reddit_id"):
            filt = {"reddit_id": rec["reddit_id"]}
        elif rec.get("url"):
            filt = {"url": rec["url"]}
        else:
            filt = {"text": rec.get("text"), "date": rec.get("date")}

        try:
            res = coll.update_one(filt, {"$set": rec}, upsert=True)
            if res.upserted_id or res.modified_count:
                upserted += 1
        except Exception as e:
            print(f"[PIPELINE] Mongo upsert error for record (url={rec.get('url')}): {e}")

    print(f"[PIPELINE] Upserted/updated {upserted} documents into {DB_NAME}.{COLLECTION_NAME}")
    print("[PIPELINE] DONE.")

# main
if __name__ == "__main__":
    run_pipeline(limit_per_sub=LIMIT_PER_SUB, fetch_top_comment=FETCH_TOP_COMMENT)
