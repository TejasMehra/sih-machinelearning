# scraper.py
import praw
import pandas as pd
from datetime import datetime, timezone, timedelta

reddit = praw.Reddit(
    client_id="OZBxt7cmjKLPynXnPrJZ3w",
    client_secret="0IiQaVvqF_1BYuDB-BTCVDBDwZaWpQ",
    username="tejasmehra04",
    password="tejmeh04",
    user_agent="SIHFloodScraper by /u/tejasmehra04"
)

KEYWORDS = ["flood", "flooding", "waterlogging", "rain", "storm", "cyclone"]
SUBREDDITS = [
    "inIndiannews", "indianews", "Kerala", "Mumbai", "Delhi",
    "Bangalore", "Chennai", "IndiaTodayLIVE", "IndiaSpeaks", "india"
]

def scrape_posts(limit_per_sub=300):  # increased from 50 → 300
    month_ago = datetime.now(timezone.utc) - timedelta(days=30)
    posts = []
    
    for sub in SUBREDDITS:
        subreddit = reddit.subreddit(sub)
        for keyword in KEYWORDS:
            # changed time_filter="week" → "month"
            for post in subreddit.search(keyword, sort="new", time_filter="month", limit=limit_per_sub):
                
                post_time = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                
                if post_time >= month_ago:
                    posts.append({
                        "date": post_time,
                        "subreddit": sub,
                        "text": (post.title or "") + " " + (post.selftext or ""),  # ensure safe concat
                        "url": post.url
                    })
    
    # Keep output EXACTLY same
    df = pd.DataFrame(posts, columns=["date", "subreddit", "text", "url"])
    return df


if __name__ == "__main__":
    df = scrape_posts(limit_per_sub=300)  # increased here too
    df.to_csv("reddit_posts.csv", index=False, encoding="utf-8-sig")
