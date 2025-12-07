# youtube_scraper.py
"""
YouTube comment scraper tuned for Indian flood/cyclone detection.

Requirements:
  pip install google-api-python-client python-dotenv

Expected:
  - A classifier wrapper available as: from classifier import IndianFloodClassifier
    The classifier should implement a method `predict(texts: List[str]) -> List[int]`
    or `predict_proba` could be used internally by the wrapper.
  - A .env file in the same directory with: YOUTUBE_API_KEY=your_key_here

Output:
  - youtube_comments_filtered.csv with columns: date, subreddit, text, url
"""

import os
import time
import csv
from datetime import datetime, timezone, timedelta
from typing import List, Tuple, Optional

from dotenv import load_dotenv
load_dotenv()

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Import your classifier wrapper (as you described)
# Make sure classifier.py with IndianFloodClassifier exists in the same directory or PYTHONPATH
from classifier import IndianFloodClassifier

# -----------------------
# CONFIG: keywords & channel queries (India-centric)
# -----------------------

# English + a few common transliterations / Hindi words for rains/floods
KEYWORDS = [
    "flood", "flooding", "waterlogging", "water log", "water-log", "rain", "rains",
    "storm", "cyclone", "tsunami", "swell", "surge", "flooded", "floods",
    # common Hindi terms / transliterations
    "baarish", "baarishh", "barish", "बारिश", "बाढ़", "baadh", "baadhh", "nadhi", "नदी", "bhari barish"
]

# Use the same tokens/names you used for SUBREDDITS as channel search queries.
# You can replace or refine to actual channel names / channel IDs later.
CHANNEL_QUERIES = [
    "inIndiannews", "indianews", "Kerala", "Mumbai", "Delhi",
    "Bangalore", "Chennai", "IndiaTodayLIVE", "IndiaSpeaks", "india"
]

# YouTube API + limits
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
if not YOUTUBE_API_KEY:
    raise RuntimeError("Please set YOUTUBE_API_KEY in your environment or .env file.")

YOUTUBE = build("youtube", "v3", developerKey=YOUTUBE_API_KEY, cache_discovery=False)

# Limits & behavior
MAX_VIDEOS_PER_QUERY = 40    # videos per (channel, keyword) query
MAX_COMMENT_PAGES = 6        # pages of commentThreads (max 100 comments per page)
API_SLEEP = 0.12             # small delay between API calls
MONTH_DELTA_DAYS = 30

CSV_OUTPUT = "youtube_comments_filtered.csv"

# -----------------------
# Utilities
# -----------------------
def month_ago_iso() -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=MONTH_DELTA_DAYS)
    return dt.isoformat().replace("+00:00", "Z")

MONTH_AGO_ISO = month_ago_iso()
MONTH_AGO_DT = datetime.now(timezone.utc) - timedelta(days=MONTH_DELTA_DAYS)

def safe_iso_to_dt(iso: str) -> Optional[datetime]:
    try:
        # e.g., '2025-11-11T14:25:52Z' -> timezone aware datetime
        return datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except Exception:
        return None

# -----------------------
# YouTube helper functions
# -----------------------
def find_channel_id(query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Search YouTube for a channel by query and return (channelId, channelTitle) or (None, None).
    """
    try:
        resp = YOUTUBE.search().list(
            q=query,
            type="channel",
            part="snippet",
            maxResults=1
        ).execute()
        time.sleep(API_SLEEP)
        items = resp.get("items", [])
        if not items:
            return None, None
        ch = items[0]
        return ch["snippet"]["channelId"], ch["snippet"]["title"]
    except HttpError as e:
        print(f"[WARN] find_channel_id('{query}') error: {e}")
        return None, None
    except Exception as e:
        print(f"[WARN] find_channel_id('{query}') unexpected error: {e}")
        return None, None

def search_videos_for_channel(channel_id: str, keyword: str, max_results: int = MAX_VIDEOS_PER_QUERY):
    """
    Search videos uploaded by channel that match keyword and are published in the past month.
    Returns list of dicts: {videoId, title, publishedAt}
    """
    out = []
    try:
        resp = YOUTUBE.search().list(
            channelId=channel_id,
            q=keyword,
            part="snippet",
            type="video",
            order="date",
            publishedAfter=MONTH_AGO_ISO,
            maxResults=max_results
        ).execute()
        time.sleep(API_SLEEP)
        for item in resp.get("items", []):
            out.append({
                "videoId": item["id"]["videoId"],
                "title": item["snippet"].get("title"),
                "publishedAt": item["snippet"].get("publishedAt")
            })
    except HttpError as e:
        print(f"[WARN] search_videos_for_channel(cid={channel_id}, kw={keyword}) error: {e}")
    except Exception as e:
        print(f"[WARN] search_videos_for_channel unexpected: {e}")
    return out

def fetch_comments_for_video(video_id: str, max_pages: int = MAX_COMMENT_PAGES):
    """
    Fetch top-level comments for a video (paginated). Returns list of dicts:
      {commentId, text, publishedAt}
    """
    comments = []
    page_token = None
    pages = 0
    while True:
        if max_pages is not None and pages >= max_pages:
            break
        try:
            resp = YOUTUBE.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=100,
                pageToken=page_token,
                textFormat="plainText",
                order="time"
            ).execute()
            time.sleep(API_SLEEP)
        except HttpError as e:
            # comments might be disabled, video removed, quota, etc.
            print(f"[WARN] fetch_comments_for_video({video_id}) error: {e}")
            break
        except Exception as e:
            print(f"[WARN] fetch_comments_for_video unexpected: {e}")
            break

        for it in resp.get("items", []):
            sn = it["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "commentId": it.get("id"),
                "text": sn.get("textDisplay", ""),
                "publishedAt": sn.get("publishedAt")
            })

        page_token = resp.get("nextPageToken")
        if not page_token:
            break
        pages += 1

    return comments

# -----------------------
# Filtering & classifier integration
# -----------------------
def filter_by_keyword_in_text(text: str, keywords: List[str]) -> bool:
    t = (text or "").lower()
    for kw in keywords:
        if kw.lower() in t:
            return True
    return False

def run_scrape_and_filter():
    # Initialize classifier
    clf = IndianFloodClassifier()  # expects your wrapper class to load the model
    print("[INFO] Classifier initialized.")

    records = []  # final records to write
    seen_comment_ids = set()

    for ch_query in CHANNEL_QUERIES:
        ch_id, ch_title = find_channel_id(ch_query)
        if not ch_id:
            print(f"[INFO] No channel found for query '{ch_query}', skipping.")
            continue
        print(f"[INFO] Using channel '{ch_title}' for query '{ch_query}' (id={ch_id})")

        # For each keyword, search channel videos
        for kw in KEYWORDS:
            videos = search_videos_for_channel(ch_id, kw)
            if not videos:
                continue

            for v in videos:
                vid = v["videoId"]
                video_url = f"https://www.youtube.com/watch?v={vid}"
                video_title = v.get("title") or ""
                # fetch comments
                comments = fetch_comments_for_video(vid)
                if not comments:
                    continue

                # Prepare texts for batch classification: prefer comment text,
                # but also consider video title as context in heuristic.
                comment_texts = []
                comment_meta = []
                for c in comments:
                    cid = c.get("commentId")
                    if not cid or cid in seen_comment_ids:
                        continue
                    dt = safe_iso_to_dt(c.get("publishedAt") or "")
                    if not dt:
                        continue
                    if dt < MONTH_AGO_DT:
                        continue
                    txt = (c.get("text") or "").strip()
                    if not txt:
                        continue

                    # Heuristic pre-filter: if comment contains any keyword -> keep candidate
                    # If not, but video_title contains keyword, still keep as candidate (lower priority),
                    # classifier will decide final label.
                    candidate = False
                    if filter_by_keyword_in_text(txt, KEYWORDS):
                        candidate = True
                    elif filter_by_keyword_in_text(video_title, KEYWORDS):
                        candidate = True

                    if not candidate:
                        # skip comment: neither comment nor video title contains any hazard keyword
                        continue

                    comment_texts.append(txt)
                    comment_meta.append((cid, dt, txt, video_url, ch_title))
                    seen_comment_ids.add(cid)

                if not comment_texts:
                    continue

                # Batch classify (expect classifier to accept list/array)
                try:
                    preds = clf.predict(comment_texts)  # returns list/array of 0/1
                except Exception as e:
                    # If wrapper uses predict_proba, try that
                    try:
                        probs = clf.predict_proba(comment_texts)  # expects [[p_neg,p_pos],...]
                        preds = [1 if p[1] >= 0.5 else 0 for p in probs]
                    except Exception as e2:
                        print(f"[ERROR] classifier failed: {e} | {e2}")
                        preds = [0] * len(comment_texts)

                # Keep only comments predicted as relevant (1)
                for i, p in enumerate(preds):
                    if int(p) == 1:
                        cid, dt, txt, vurl, ch_title_real = comment_meta[i]
                        records.append({
                            "date": dt.astimezone(timezone.utc).isoformat(),
                            "subreddit": ch_title_real,
                            "text": txt.replace("\n", " ").strip(),
                            "url": vurl
                        })

                # small pause
                time.sleep(API_SLEEP)

    # Write CSV with exact columns expected by pipeline
    if records:
        # ensure deterministic ordering (optional)
        records_sorted = sorted(records, key=lambda r: r["date"])
    else:
        records_sorted = []

    with open(CSV_OUTPUT, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["date", "subreddit", "text", "url"])
        writer.writeheader()
        for r in records_sorted:
            writer.writerow(r)

    print(f"[OK] Wrote {len(records_sorted)} filtered comments to {CSV_OUTPUT}")

# -----------------------
# Entry point
# -----------------------
if __name__ == "__main__":
    print("[INFO] Starting YouTube scrape + classifier filtering (past month).")
    run_scrape_and_filter()
