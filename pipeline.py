# pipeline.py
"""
Final pipeline: scrape -> classify -> hazard keyword extraction -> geocode ->
reddit engagement enrichment -> build normalized docs -> upsert to MongoDB

Adds hazard-focused keywords and eventType via hazard_keywords.enrich_with_hazard_keywords.
Preserves original engagement fields (reddit_* and youtube fields).
Saves CSV backup 'processed_posts_with_eventtype.csv'.
"""

import os
from datetime import datetime, timezone
from urllib.parse import urlparse, parse_qs

import pandas as pd
import numpy as np
from pymongo import MongoClient

# Local modules - must exist in project
from scraper import scrape_posts
from classifier import IndianFloodClassifier
from geolocation import geocode_dataframe
from reddit_engagement import enrich_with_reddit_engagement

# hazard keyword module (new). If missing, fallback to no-op
try:
    from hazard_keywords import enrich_with_hazard_keywords
    HAZARD_KW_AVAILABLE = True
except Exception:
    HAZARD_KW_AVAILABLE = False

# Optional YouTube API support (best-effort)
try:
    from googleapiclient.discovery import build
    YT_AVAILABLE = True
except Exception:
    YT_AVAILABLE = False

# ---------- Config ----------
MONGO_URI = os.getenv("MONGO_URI", "mongodb+srv://suryansh:GWkKOheUB1gPTJLR@natours.umlxclk.mongodb.net/Users?retryWrites=true&w=majority&appName=SIH")
DB_NAME = os.getenv("DB_NAME", "Users")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "Social_Media_Analysis")

LIMIT_PER_SUB = int(os.getenv("LIMIT_PER_SUB", "200"))
REDDIT_CACHE = os.getenv("REDDIT_CACHE", "reddit_cache.json")
REDDIT_RATE_DELAY = float(os.getenv("REDDIT_RATE_DELAY", "0.12"))

CSV_BACKUP = os.getenv("PROCESSED_CSV", "processed_posts_with_eventtype.csv")

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", None)
YT_SERVICE = None
if YOUTUBE_API_KEY and YT_AVAILABLE:
    try:
        YT_SERVICE = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    except Exception:
        YT_SERVICE = None

EVENT_TYPE_DEFAULT = "flood"  # pipeline focuses on flood domain

# ---------- Helpers ----------
def utc_now_isoz():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def to_isoz(dt):
    """Convert various datetime-like inputs to ISO Z string or return None."""
    if dt is None:
        return None
    try:
        if isinstance(dt, pd.Timestamp):
            if pd.isna(dt):
                return None
            if dt.tzinfo is None:
                dt = dt.tz_localize(timezone.utc)
            else:
                dt = dt.tz_convert(timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    if isinstance(dt, datetime):
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        if isinstance(dt, (int, float)):
            return datetime.fromtimestamp(float(dt), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    try:
        parsed = pd.to_datetime(str(dt), utc=True)
        if pd.isna(parsed):
            return None
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None

def infer_platform(row):
    if row.get("subreddit"):
        return "reddit"
    url = row.get("url") or ""
    if url:
        host = urlparse(url).netloc.lower()
        if "reddit.com" in host or "redd.it" in host:
            return "reddit"
        if "youtube.com" in host or "youtu.be" in host:
            return "youtube"
        if "facebook.com" in host or "fb.com" in host:
            return "facebook"
        if "x.com" in host or "twitter.com" in host or "t.co" in host:
            return "x"
        return "web"
    return "unknown"

def ensure_numeric(v, default=0):
    try:
        if v is None:
            return default
        if isinstance(v, (int, float)):
            return v
        if isinstance(v, (np.integer, np.floating)):
            return v.item()
        return float(v)
    except Exception:
        return default

def _clean_value(v):
    """Recursively convert values to Mongo-serializable native Python types."""
    # pandas NA/NaT
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass

    # numpy array -> list
    if isinstance(v, np.ndarray):
        return [_clean_value(x) for x in v.tolist()]

    # numpy scalar
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)

    # pandas Timestamp
    if isinstance(v, pd.Timestamp):
        return to_isoz(v)

    # python datetime
    if isinstance(v, datetime):
        return v.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # dict -> recursively clean
    if isinstance(v, dict):
        return {k: _clean_value(val) for k, val in v.items()}

    # list/tuple -> clean elements
    if isinstance(v, (list, tuple)):
        return [_clean_value(x) for x in v]

    # bytes
    if isinstance(v, (bytes, bytearray)):
        try:
            return v.decode("utf-8")
        except Exception:
            return str(v)

    # primitive types
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v

    # fallback
    try:
        return str(v)
    except Exception:
        return None

def clean_for_mongo(doc: dict) -> dict:
    return {k: _clean_value(v) for k, v in doc.items()}

# ---------- Pipeline ----------
def run_pipeline(limit_per_sub=LIMIT_PER_SUB):
    print("[PIPELINE] Scraping posts...")
    df = scrape_posts(limit_per_sub=limit_per_sub)
    print(f"[PIPELINE] Scraped rows: {len(df)}")

    if df.empty:
        print("[PIPELINE] No data scraped. Exiting.")
        return

    # remove duplicate column names
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    # ensure text exists
    if "text" not in df.columns:
        df["text"] = (df.get("title", "").fillna("") + " " + df.get("selftext", "").fillna("")).str.strip()
    df["text"] = df["text"].fillna("")

    # normalize date -> post_ts_raw
    if "date" in df.columns:
        df["post_ts_raw"] = df["date"].apply(to_isoz)
    elif "created_utc" in df.columns:
        df["post_ts_raw"] = df["created_utc"].apply(to_isoz)
    else:
        df["post_ts_raw"] = None

    # dedupe
    if "reddit_id" in df.columns and df["reddit_id"].notna().any():
        before = len(df)
        df = df.drop_duplicates(subset=["reddit_id"])
        print(f"[PIPELINE] Deduped by reddit_id: {before} -> {len(df)}")
    else:
        if "url" in df.columns:
            before = len(df)
            df = df.drop_duplicates(subset=["url"])
            print(f"[PIPELINE] Deduped by url: {before} -> {len(df)}")

    # classifier
    print("[PIPELINE] Loading classifier...")
    clf = IndianFloodClassifier()
    df["flood_label"] = 0
    for i, txt in enumerate(df["text"].fillna("").astype(str)):
        try:
            df.at[i, "flood_label"] = clf.predict(txt)
        except Exception:
            df.at[i, "flood_label"] = 0

    # basic flood keyword sanity filter
    FLOOD_KEYWORDS = [
        "flood", "flooded", "flooding", "waterlogging", "waterlogged", "rain", "storm", "cyclone",
        "deluge", "tide", "swell", "surge", "tsunami", "inundat", "water level"
    ]
    def contains_keyword(s):
        s = str(s).lower()
        return any(k in s for k in FLOOD_KEYWORDS)

    pre = len(df)
    df = df[(df["flood_label"] == 1) & (df["text"].apply(contains_keyword))]
    print(f"[PIPELINE] After classification+keyword filter: {pre} -> {len(df)}")

    if df.empty:
        print("[PIPELINE] No classified flood posts. Exiting.")
        return

    # hazard keyword extraction (adds keywords_list, keywords, hazard_tags, eventType)
    if HAZARD_KW_AVAILABLE:
        print("[PIPELINE] Extracting hazard keywords & event types...")
        try:
            df = enrich_with_hazard_keywords(df, text_col="text", max_keywords=6, max_entities=4)
        except Exception as e:
            print("[PIPELINE] Hazard keyword extraction failed:", e)
            df["keywords_list"] = df.get("keywords_list", [[] for _ in range(len(df))])
            df["keywords"] = df.get("keywords", "")
            df["hazard_tags"] = df.get("hazard_tags", [[] for _ in range(len(df))])
            df["eventType"] = df.get("eventType", EVENT_TYPE_DEFAULT)
    else:
        print("[PIPELINE] hazard_keywords module missing — skipping keyword extraction.")
        df["keywords_list"] = [[] for _ in range(len(df))]
        df["keywords"] = ""
        df["hazard_tags"] = [[] for _ in range(len(df))]
        df["eventType"] = EVENT_TYPE_DEFAULT

    # geocoding (should add 'lat' and 'lon')
    print("[PIPELINE] Geocoding...")
    try:
        df = geocode_dataframe(df, column="text")
    except Exception as e:
        print("[PIPELINE] Geocoding failed:", e)
    if "lat" not in df.columns:
        df["lat"] = None
    if "lon" not in df.columns:
        df["lon"] = None

    # reddit engagement enrichment
    print("[PIPELINE] Enriching with reddit engagement (cached)...")
    try:
        df = enrich_with_reddit_engagement(df, url_col="url", subreddit_col="subreddit", cache_path=REDDIT_CACHE, rate_delay=REDDIT_RATE_DELAY, compute_score=True)
    except Exception as e:
        print("[PIPELINE] Reddit enrichment failed:", e)
        # ensure columns exist
        for c in ["reddit_score", "reddit_num_comments", "reddit_upvote_ratio", "reddit_engagement_score", "reddit_top_comment"]:
            if c not in df.columns:
                df[c] = 0

    # optional YT metrics (best-effort)
    if YT_SERVICE is not None:
        print("[PIPELINE] Enriching YouTube metrics (best-effort)...")
        for idx, row in df.iterrows():
            url = str(row.get("url") or "")
            vid = None
            try:
                parsed = urlparse(url)
                if "youtu" in parsed.netloc:
                    qs = parse_qs(parsed.query)
                    vid = qs.get("v", [None])[0] or parsed.path.strip("/")
            except Exception:
                vid = None
            if vid:
                try:
                    resp = YT_SERVICE.videos().list(part="statistics", id=vid).execute()
                    items = resp.get("items", [])
                    if items:
                        stats = items[0].get("statistics", {})
                        df.at[idx, "yt_view_count"] = int(stats.get("viewCount", 0))
                        df.at[idx, "yt_like_count"] = int(stats.get("likeCount", 0)) if stats.get("likeCount") else 0
                        df.at[idx, "yt_comment_count"] = int(stats.get("commentCount", 0)) if stats.get("commentCount") else 0
                except Exception:
                    pass
            else:
                for c in ["yt_view_count", "yt_like_count", "yt_comment_count"]:
                    if c not in df.columns:
                        df[c] = 0
    else:
        for c in ["yt_view_count", "yt_like_count", "yt_comment_count"]:
            if c not in df.columns:
                df[c] = 0

    # keep engagementScore as reddit_engagement_score for compatibility
    df["engagementScore"] = df.get("reddit_engagement_score", 0)

    # Build final documents
    print("[PIPELINE] Building final documents and saving CSV backup...")
    docs = []
    collected_at = utc_now_isoz()
    for _, row in df.iterrows():
        text = str(row.get("text") or "").strip()
        url = str(row.get("url") or "").strip()
        if (not text) and (not url):
            # skip empty rows (prevents unknown rows)
            continue

        platform = infer_platform(row)
        source = "unknown"
        if platform == "reddit":
            source = "reddit_api"
        elif platform == "youtube":
            source = "youtube_api"
        elif platform == "facebook":
            source = "facebook_api"
        elif platform == "x":
            source = "x_api"
        elif platform == "web":
            source = "web"

        # lat/lon numeric conversion
        lat = row.get("lat", None)
        lon = row.get("lon", None)
        try:
            lat = float(lat) if lat not in (None, "", "None") else None
            lon = float(lon) if lon not in (None, "", "None") else None
        except Exception:
            lat, lon = None, None

        post_ts = to_isoz(row.get("post_ts_raw") or row.get("reddit_created_utc") or row.get("date")) or utc_now_isoz()

        # preserve reddit engagement fields
        reddit_score = int(ensure_numeric(row.get("reddit_score", 0)))
        reddit_num_comments = int(ensure_numeric(row.get("reddit_num_comments", 0)))
        reddit_upvote_ratio = float(ensure_numeric(row.get("reddit_upvote_ratio", 0.0)))
        reddit_engagement_score = float(ensure_numeric(row.get("reddit_engagement_score", 0.0)))
        reddit_top_comment = row.get("reddit_top_comment", "")

        # youtube metrics
        yt_view_count = int(ensure_numeric(row.get("yt_view_count", 0)))
        yt_like_count = int(ensure_numeric(row.get("yt_like_count", 0)))
        yt_comment_count = int(ensure_numeric(row.get("yt_comment_count", 0)))

        # keywords/hazard fields - ensure types
        keywords_list = row.get("keywords_list") if row.get("keywords_list") else []
        if isinstance(keywords_list, str):
            keywords_list = [k.strip() for k in keywords_list.split(",") if k.strip()]
        keywords_str = ", ".join(keywords_list) if keywords_list else (row.get("keywords") or "")
        hazard_tags = row.get("hazard_tags") if row.get("hazard_tags") else []
        eventType = row.get("eventType") or EVENT_TYPE_DEFAULT

        doc = {
            "platform": platform,
            "eventType": eventType,
            "latitude": lat,
            "longitude": lon,
            "text": text,
            "source": source,
            "url": url,
            # preserved engagement fields
            "reddit_score": reddit_score,
            "reddit_num_comments": reddit_num_comments,
            "reddit_upvote_ratio": reddit_upvote_ratio,
            "reddit_engagement_score": reddit_engagement_score,
            "reddit_top_comment": reddit_top_comment,
            # youtube metrics
            "yt_view_count": yt_view_count,
            "yt_like_count": yt_like_count,
            "yt_comment_count": yt_comment_count,
            # legacy convenience
            "engagementScore": reddit_engagement_score,
            "postTimestamp": post_ts,
            "collectedAt": collected_at,
            "keywords": keywords_str,
            "keywords_list": keywords_list,
            "hazard_tags": hazard_tags,
            "raw": {
                "original_subreddit": row.get("subreddit"),
                "original_reddit_id": row.get("reddit_id"),
                "raw_url": url
            }
        }
        docs.append(doc)

    # CSV backup
    try:
        df_out = pd.DataFrame(docs)
        df_out.to_csv(CSV_BACKUP, index=False, encoding="utf-8-sig")
        print(f"[PIPELINE] Saved CSV backup: {CSV_BACKUP} ({len(docs)} rows)")
    except Exception as e:
        print("[PIPELINE] Failed to save CSV backup:", e)

    # Upsert into MongoDB
    print("[PIPELINE] Upserting documents into MongoDB...")
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    coll = db[COLLECTION_NAME]

    upserted = 0
    for d in docs:
        if d.get("url"):
            filt = {"platform": d["platform"], "url": d["url"]}
        else:
            filt = {"platform": d["platform"], "postTimestamp": d["postTimestamp"], "latitude": d["latitude"], "longitude": d["longitude"]}
        clean_doc = clean_for_mongo(d)
        try:
            res = coll.update_one(filt, {"$set": clean_doc}, upsert=True)
            if res.upserted_id or res.modified_count:
                upserted += 1
        except Exception as e:
            print(f"[PIPELINE] Mongo upsert error for url={d.get('url')}: {e}")

    print(f"[PIPELINE] Upserted/updated {upserted} documents into {DB_NAME}.{COLLECTION_NAME}")
    print("[PIPELINE] Done.")

if __name__ == "__main__":
    run_pipeline()
