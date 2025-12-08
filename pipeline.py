# pipeline.py
import pandas as pd
from scraper import scrape_posts
from classifier import IndianFloodClassifier
from geolocation import geocode_dataframe
from pymongo import MongoClient

# =========================
# MongoDB Setup
# =========================
MONGO_URI = "mongodb+srv://suryansh:GWkKOheUB1gPTJLR@natours.umlxclk.mongodb.net/Users?retryWrites=true&w=majority&appName=SIH"
DB_NAME = "Users"          # database name
COLLECTION_NAME = "Social_Media_Analysis"  # collection name

# Flood-related keywords for sanity filter
FLOOD_KEYWORDS = [
    "flood", "flooded", "flooding", "rain", "rainfall", "monsoon",
    "waterlogging", "dam", "overflow", "river", "inundated", "cyclone",
    "deluge", "storm", "cloudburst"
]

def is_flood_related(text: str) -> bool:
    """Simple keyword sanity filter"""
    text_lower = str(text).lower()
    return any(word in text_lower for word in FLOOD_KEYWORDS)


def dedupe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Defensive dedupe: url -> exact text -> optional fuzzy dedupe"""
    initial = len(df)

    # 1) drop duplicates by URL (fast and deterministic)
    if "url" in df.columns:
        df = df.drop_duplicates(subset=["url"])
    # 2) drop exact text duplicates
    df = df.drop_duplicates(subset=["text"])
    df = df.reset_index(drop=True)
    after_exact = len(df)
    print(f"[INFO] Dedupe: {initial - after_exact} rows removed by url/text exact dedupe")

    # 3) optional fuzzy dedupe using TF-IDF + cosine similarity (best-effort; may be slow)
    try:
        if len(df) > 1:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            texts = df["text"].fillna("").astype(str).tolist()
            vec = TfidfVectorizer(max_features=2000).fit_transform(texts)
            sim = cosine_similarity(vec)
            n = len(texts)
            keep = np.ones(n, dtype=bool)
            threshold = 0.92  # tune: 0.8-0.95
            for i in range(n):
                if not keep[i]:
                    continue
                dup_idx = np.where((sim[i] >= threshold) & (np.arange(n) > i))[0]
                keep[dup_idx] = False
            df = df[keep].reset_index(drop=True)
            print(f"[INFO] Fuzzy dedupe applied, {np.sum(~keep)} near-duplicates removed")
    except Exception as e:
        print(f"[WARN] fuzzy dedupe skipped: {e}")

    return df


def run_pipeline(limit_per_sub=300):
    print("Scraping posts...")
    df = scrape_posts(limit_per_sub=limit_per_sub)
    print(f"[INFO] Scraped {len(df)} rows")

    # Defensive dedupe immediately
    df = dedupe_dataframe(df)

    if df.empty:
        print("⚠️ No posts scraped.")
        return

    print("Classifying posts...")
    clf = IndianFloodClassifier()
    labels = []
    for text in df["text"].fillna(""):
        try:
            label = clf.predict(text)
        except Exception as e:
            # fallback: if classifier expects batch or throws, treat as 0
            print(f"[WARN] classifier error on one text: {e}")
            label = 0
        labels.append(label)
    df["flood_label"] = labels

    # Keep only posts classified as flood AND containing flood keywords
    df = df[(df["flood_label"] == 1) & (df["text"].apply(is_flood_related))]
    df = df.reset_index(drop=True)
    print(f"[INFO] {len(df)} posts after classifier + keyword sanity filter")

    if df.empty:
        print("⚠️ No posts to geocode or insert.")
        return

    # Safe geocoding: try to extract city from subreddit or text first (fast), else call geocode_dataframe
    KNOWN_CITIES = {
        "chennai": (13.0827, 80.2707),
        "mumbai": (19.0760, 72.8777),
        "delhi": (28.7041, 77.1025),
        "bangalore": (12.9716, 77.5946),
        "kolkata": (22.5726, 88.3639),
        "hyderabad": (17.3850, 78.4867),
        "pune": (18.5204, 73.8567),
        "ahmedabad": (23.0225, 72.5714),
        "lucknow": (26.8467, 80.9462),
        "jaipur": (26.9124, 75.7873),
    }

    def extract_city_coords(row):
        sub = str(row.get("subreddit", "")).lower()
        txt = str(row.get("text", "")).lower()
        # check subreddit first
        for k, v in KNOWN_CITIES.items():
            if k in sub:
                return v
        # then check text
        for k, v in KNOWN_CITIES.items():
            if k in txt:
                return v
        return None

    df["city_coords"] = df.apply(extract_city_coords, axis=1)

    # For rows without city_coords, call geocode_dataframe (your existing helper)
    to_geocode_idx = df[df["city_coords"].isnull()].index
    if len(to_geocode_idx) > 0:
        try:
            print(f"[INFO] Geocoding {len(to_geocode_idx)} rows via geocode_dataframe...")
            sub_df = df.loc[to_geocode_idx].copy()
            geocoded = geocode_dataframe(sub_df, column="text")
            # Expect geocode_dataframe to add 'lat' and 'lon' columns to returned df
            # Update main df with lat/lon where available
            for idx, row in geocoded.iterrows():
                if "lat" in geocoded.columns and "lon" in geocoded.columns:
                    df.at[idx, "lat"] = row.get("lat")
                    df.at[idx, "lon"] = row.get("lon")
        except Exception as e:
            print(f"[WARN] geocode_dataframe failed: {e}")

    # Fill lat/lon from city_coords when available
    for idx, row in df[df["city_coords"].notnull()].iterrows():
        lat, lon = row["city_coords"]
        df.at[idx, "lat"] = lat
        df.at[idx, "lon"] = lon

    # drop helper column
    if "city_coords" in df.columns:
        df = df.drop(columns=["city_coords"])

    # Final reset & info
    df = df.reset_index(drop=True)
    print(f"[INFO] Geocoding complete. {df['lat'].notnull().sum()} posts have coordinates out of {len(df)}")

    print(f"Pipeline complete. {len(df)} posts ready for export and DB insert")

    # =========================
    # Save to CSV
    # =========================
    csv_path = "processed_posts.csv"
    # ensure columns order includes lat/lon if available
    cols = ["date", "subreddit", "text", "url", "flood_label"]
    if "lat" in df.columns and "lon" in df.columns:
        cols += ["lat", "lon"]
    df.to_csv(csv_path, index=False)
    print(f"📁 Saved {len(df)} posts to {csv_path}")

    # =========================
    # Save to MongoDB
    # =========================
    if not df.empty:
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]

        # Convert DataFrame to list of dicts
        records = df.to_dict("records")

        # Insert into MongoDB
        try:
            collection.insert_many(records)
            print(f"✅ Inserted {len(records)} posts into MongoDB collection '{COLLECTION_NAME}'")
        except Exception as e:
            print(f"[ERROR] Failed to insert into MongoDB: {e}")
    else:
        print("⚠️ No posts to insert into MongoDB.")


if __name__ == "__main__":
    run_pipeline(limit_per_sub=300)
