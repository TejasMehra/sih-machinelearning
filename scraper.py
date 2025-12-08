# scraper.py
import praw
import pandas as pd
from datetime import datetime, timezone, timedelta

reddit = praw.Reddit(
    client_id="OZBxt7cmjKLPynXnPrJZ3w",
    client_secret="0IiQaVvqF_1BYuDB-BTCVDBDwZaWpQ",
    username="tejasmehra04",
    password="tejmeh04",
    user_agent="SIHFloodScraper by /u/tejasmehra04",
    check_for_async=False
)

KEYWORDS = ["flood", "flooding", "waterlogging", "rain", "storm", "cyclone"]
SUBREDDITS = [
    "inIndiannews", "indianews", "Kerala", "Mumbai", "Delhi",
    "Bangalore", "Chennai", "IndiaTodayLIVE", "IndiaSpeaks", "india"
]

def scrape_posts(limit_per_sub=300):
    """
    Scrape posts from the configured SUBREDDITS for KEYWORDS in the past month.
    Deduplicate by post.id to avoid repeats when a post matches multiple keywords.
    Returns DataFrame with columns: date, subreddit, text, url
    """
    month_ago = datetime.now(timezone.utc) - timedelta(days=30)
    posts = []
    seen_ids = set()

    for sub in SUBREDDITS:
        try:
            subreddit = reddit.subreddit(sub)
        except Exception as e:
            print(f"[WARN] Could not access subreddit '{sub}': {e}")
            continue

        for keyword in KEYWORDS:
            try:
                results = subreddit.search(keyword, sort="new", time_filter="month", limit=limit_per_sub)
            except Exception as e:
                print(f"[WARN] search failed on subreddit='{sub}' keyword='{keyword}': {e}")
                continue

            for post in results:
                try:
                    pid = getattr(post, "id", None)
                    if not pid:
                        continue
                    # dedupe by reddit post id
                    if pid in seen_ids:
                        continue

                    post_time = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                    if post_time < month_ago:
                        continue

                    title = getattr(post, "title", "") or ""
                    selftext = getattr(post, "selftext", "") or ""
                    text = (title + " " + selftext).strip()

                    posts.append({
                        "id": pid,
                        "date": post_time,
                        "subreddit": sub,
                        "text": text,
                        "url": getattr(post, "url", "")
                    })
                    seen_ids.add(pid)
                except Exception:
                    # skip problematic post
                    continue

    # Force correct columns even if posts is empty (and keep same schema)
    df = pd.DataFrame(posts)
    # If id present, drop it so pipeline output matches expected columns
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    # Ensure column order
    df = df.reindex(columns=["date", "subreddit", "text", "url"])
    return df


if __name__ == "__main__":
    df = scrape_posts(limit_per_sub=300)
    df.to_csv("reddit_posts.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Scraped {len(df)} posts and wrote reddit_posts.csv")
