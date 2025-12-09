# pipeline.py
"""
Main pipeline glue for SIH social-media ingestion.
- Scrapes reddit via scraper.scrape_posts()
- Classifies with IndianFloodClassifier (needs flood_classifier.pkl present)
- Extracts hazard keywords (hazard_keywords.enrich_with_hazard_keywords)
- Keeps posts that are flood OR other hazard types (tsunami, earthquake)
- Geocodes via geolocation.geocode_dataframe (assumed present)
- Enriches reddit engagement via reddit_engagement.enrich_reddit_engagement
- Builds final documents, saves CSV backup and upserts to MongoDB
"""
import os
import pandas as pd
from datetime import datetime, timezone
from scraper import scrape_posts
from hazard_keywords import enrich_with_hazard_keywords
from reddit_engagement import enrich_reddit_engagement
from classifier import IndianFloodClassifier
from pymongo import MongoClient
import json
import numpy as np

# Config
MONGO_URI = os.getenv("MONGO_URI", "mongodb+srv://suryansh:GWkKOheUB1gPTJLR@natours.umlxclk.mongodb.net/Users?retryWrites=true&w=majority")
DB_NAME = os.getenv("DB_NAME", "Users")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "Social_Media_Analysis")

FLOOD_KEYWORDS = [
    "flood", "flooded", "flooding", "rain", "rainfall", "monsoon",
    "waterlogging", "dam", "overflow", "river", "inundated", "cyclone",
    "deluge", "storm", "cloudburst", "tsunami", "earthquake", "quake"
]

def to_iso(val):
    """Convert possible timestamp to ISO string, return None on failure/NaT."""
    if val is None:
        return None
    try:
        if isinstance(val, str):
            # already ISO-like?
            return val
        ts = pd.to_datetime(val)
        if pd.isna(ts):
            return None
        return ts.isoformat()
    except Exception:
        return None

def _none_if_missing_numeric(x):
    """Return None if x is None-like or equals 0 (for fields where 0 means absent)."""
    if x is None:
        return None
    # treat nan
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    # If integer/float and exactly zero, treat as None (this is for yt fields etc.)
    try:
        if (isinstance(x, (int, float, np.integer, np.floating)) and float(x) == 0.0):
            return None
    except Exception:
        pass
    return x

def build_document(row):
    """Return dict matching desired output schema for Mongo (match the screenshot)."""
    # assume row is a dict or pandas Series
    r = dict(row)

    platform = "reddit" if r.get("reddit_id") else (r.get("platform") or "unknown")
    eventType = r.get("eventType") or "unknown"
    # latitude/longitude: use 'lat'/'lon' if present (legacy) else 'latitude'/'longitude'
    lat = r.get("lat", r.get("latitude", None))
    lon = r.get("lon", r.get("longitude", None))
    # text and source/url
    text = r.get("text", "") or ""
    source = "reddit_api" if platform == "reddit" else (r.get("source") or "unknown")
    url = r.get("url", "") or r.get("raw_url", "")

    # reddit/raw numeric fields
    reddit_score = r.get("reddit_score", None)
    reddit_num_comments = r.get("reddit_num_comments", None)
    reddit_upvote_ratio = r.get("reddit_upvote_ratio", None)
    reddit_top_comment = r.get("reddit_top_comment", None)

    # engagement scoreboard (pipeline earlier computed reddit_engagement_score)
    reddit_engagement_score = r.get("reddit_engagement_score", None)
    # Use reddit_engagement_score as the main engagementScore (matching previous behavior)
    engagementScore = reddit_engagement_score if reddit_engagement_score is not None else None

    # likes and shares should be None for reddit posts (keep reddit_score in raw)
    likes = None
    shares = None

    # comments should be numeric (0 allowed) — if missing, set None
    comments = None
    try:
        if reddit_num_comments is not None and not pd.isna(reddit_num_comments):
            comments = int(reddit_num_comments)
    except Exception:
        comments = None

    upvoteRatio = None
    try:
        if reddit_upvote_ratio is not None and not pd.isna(reddit_upvote_ratio):
            upvoteRatio = float(reddit_upvote_ratio)
    except Exception:
        upvoteRatio = None

    postTimestamp = to_iso(r.get("date") or r.get("reddit_created_utc") or r.get("postTimestamp"))
    collectedAt = datetime.now(timezone.utc).isoformat()

    # keywords fields (string + list)
    keywords_list = r.get("keywords_list") or []
    # If keywords_list is a string (CSV), convert to list
    if isinstance(keywords_list, str):
        # attempt to parse bracketed repr or CSV
        try:
            # remove surrounding [] if present
            ks = keywords_list.strip()
            if ks.startswith("[") and ks.endswith("]"):
                # simple eval safe-ish: remove quotes then split
                ks_clean = ks[1:-1].strip()
                if ks_clean == "":
                    keywords_list = []
                else:
                    # split on comma, strip quotes/spaces
                    toks = [t.strip().strip("'\"") for t in ks_clean.split(",")]
                    keywords_list = [t for t in toks if t]
            else:
                keywords_list = [k.strip() for k in ks.split(",") if k.strip()]
        except Exception:
            keywords_list = []

    keywords = r.get("keywords")
    if not keywords and keywords_list:
        keywords = ", ".join([str(x) for x in keywords_list])

    hazard_tags = r.get("hazard_tags") or []
    if isinstance(hazard_tags, str):
        try:
            hazard_tags = json.loads(hazard_tags)
        except Exception:
            hazard_tags = [t.strip() for t in hazard_tags.split(",") if t.strip()]

    # Build raw object similar to screenshot but convert absent YT fields to None
    raw = {
        "original_subreddit": r.get("subreddit") or (r.get("raw", {}) or {}).get("original_subreddit"),
        "original_reddit_id": r.get("reddit_id") or (r.get("raw", {}) or {}).get("original_reddit_id"),
        "raw_url": url,
        "reddit_is_gallery": bool(r.get("reddit_is_gallery") or (r.get("raw", {}) or {}).get("reddit_is_gallery", False)),
        "reddit_is_video": bool(r.get("reddit_is_video") or (r.get("raw", {}) or {}).get("reddit_is_video", False)),
        # keep reddit metrics in raw (use None when missing)
        "reddit_score": None if r.get("reddit_score") is None else r.get("reddit_score"),
        "reddit_num_comments": None if r.get("reddit_num_comments") is None else r.get("reddit_num_comments"),
        "reddit_upvote_ratio": None if r.get("reddit_upvote_ratio") is None else r.get("reddit_upvote_ratio"),
        "reddit_top_comment": reddit_top_comment if reddit_top_comment else None,
        # youtube fields: treat 0 as None because reddit posts won't have these
        "yt_view_count": _none_if_missing_numeric(r.get("yt_view_count") or (r.get("raw", {}) or {}).get("yt_view_count")),
        "yt_like_count": _none_if_missing_numeric(r.get("yt_like_count") or (r.get("raw", {}) or {}).get("yt_like_count")),
        "yt_comment_count": _none_if_missing_numeric(r.get("yt_comment_count") or (r.get("raw", {}) or {}).get("yt_comment_count")),
        # reddit engagement numeric raw (keep normalized score if present)
        "reddit_engagement_score": None if r.get("reddit_engagement_score") is None else r.get("reddit_engagement_score")
    }

    doc = {
        "platform": platform,
        "eventType": eventType,
        "latitude": float(lat) if lat not in (None, "", np.nan) else None,
        "longitude": float(lon) if lon not in (None, "", np.nan) else None,
        "text": text,
        "source": source,
        "url": url,
        "likes": likes,
        "comments": comments,
        "shares": shares,
        "upvoteRatio": upvoteRatio,
        "engagementScore": engagementScore,
        "postTimestamp": postTimestamp,
        "collectedAt": collectedAt,
        "keywords": keywords,
        "keywords_list": keywords_list,
        "hazard_tags": hazard_tags,
        "raw": raw
    }
    return doc

def clean_for_mongo(d: dict):
    """Sanitize doc for Mongo: remove nan/NaT, ensure serializable."""
    out = {}
    for k, v in d.items():
        # handle nested dicts/lists
        if isinstance(v, dict):
            out[k] = clean_for_mongo(v)
            continue
        if isinstance(v, list):
            # clean list items
            cleaned = []
            for item in v:
                if item is None:
                    continue
                try:
                    if pd.isna(item):
                        continue
                except Exception:
                    pass
                cleaned.append(item)
            out[k] = cleaned
            continue
        # primitives
        try:
            if pd.isna(v):
                out[k] = None
                continue
        except Exception:
            pass
        # convert numpy types
        if isinstance(v, (np.integer, np.floating)):
            v = v.item()
        out[k] = v
    return out

def run_pipeline(limit_per_sub=200):
    print("[PIPELINE] Scraping posts...")
    df = scrape_posts(limit_per_sub=limit_per_sub)
    print(f"[PIPELINE] Scraped rows: {len(df)}")
    if "reddit_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["reddit_id"])
        print(f"[PIPELINE] Deduped by reddit_id: {before} -> {len(df)}")

    print("[PIPELINE] Loading classifier...")
    clf = IndianFloodClassifier()
    df["text"] = df["text"].fillna("")
    df["flood_label"] = df["text"].apply(lambda t: clf.predict(t))

    print("[PIPELINE] Extracting hazard keywords & event types...")
    try:
        df = enrich_with_hazard_keywords(df, text_col="text")
    except TypeError:
        df = enrich_with_hazard_keywords(df)

    allowed_events = set(["flood", "tsunami", "earthquake", "high_wave", "storm", "cloudburst"])
    pre_count = len(df)
    df = df[(df["flood_label"] == 1) | (df["eventType"].isin(list(allowed_events)))]
    print(f"[PIPELINE] After classification+keyword filter: {pre_count} -> {len(df)}")

    print("[PIPELINE] Geocoding...")
    try:
        from geolocation import geocode_dataframe
        df = geocode_dataframe(df, column="text")
    except Exception as e:
        print(f"[PIPELINE] Geocoding skipped/failed: {e}")

    print("[PIPELINE] Enriching with reddit engagement (cached)...")
    try:
        df = enrich_reddit_engagement(df)
    except Exception as e:
        print(f"[PIPELINE] Reddit engagement enrichment failed: {e}")

    print("[PIPELINE] Building final documents and saving CSV backup...")
    docs = []
    for _, row in df.iterrows():
        doc = build_document(row.to_dict())
        docs.append(doc)

    backup_csv = "processed_posts_with_eventtype.csv"
    pd.DataFrame(docs).to_csv(backup_csv, index=False, encoding="utf-8-sig")
    print(f"[PIPELINE] Saved CSV backup: {backup_csv} ({len(docs)} rows)")

    if docs:
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        col = db[COLLECTION_NAME]
        upserted = 0
        for d in docs:
            clean_doc = clean_for_mongo(d)
            # create a stable unique key: prefer original reddit id then url
            unique_key = {}
            raw = clean_doc.get("raw", {})
            if raw and raw.get("original_reddit_id"):
                unique_key = {"raw.original_reddit_id": raw.get("original_reddit_id")}
            elif clean_doc.get("url"):
                unique_key = {"url": clean_doc.get("url")}
            else:
                unique_key = {"text": clean_doc.get("text", "")[:200], "postTimestamp": clean_doc.get("postTimestamp")}

            try:
                col.update_one(unique_key, {"$set": clean_doc}, upsert=True)
                upserted += 1
            except Exception as e:
                print(f"[PIPELINE] Mongo upsert error for record (url={clean_doc.get('url')}): {e}")

        print(f"[PIPELINE] Upserted/updated {upserted} documents into {DB_NAME}.{COLLECTION_NAME}")
    else:
        print("[PIPELINE] No docs to upsert.")

    print("[PIPELINE] Done.")

if __name__ == "__main__":
    run_pipeline(limit_per_sub=200)
