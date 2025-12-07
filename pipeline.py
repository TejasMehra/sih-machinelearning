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


def run_pipeline(limit_per_sub=50):
    print("Scraping posts...")
    df = scrape_posts(limit_per_sub=limit_per_sub)

    print("Classifying posts...")
    clf = IndianFloodClassifier()
    labels = []

    for text in df["text"].fillna(""):
        label = clf.predict(text)
        labels.append(label)

    df["flood_label"] = labels

    # ✅ Keep only posts classified as flood AND containing flood keywords
    df = df[(df["flood_label"] == 1) & (df["text"].apply(is_flood_related))]

    print("Geocoding posts...")
    df = geocode_dataframe(df, column="text")

    print(f"Pipeline complete. {len(df)} posts ready for export and DB insert")

    # =========================
    # Save to CSV
    # =========================
    csv_path = "processed_posts.csv"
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
        collection.insert_many(records)
        print(f"✅ Inserted {len(records)} posts into MongoDB collection '{COLLECTION_NAME}'")
    else:
        print("⚠️ No posts to insert into MongoDB.")


if __name__ == "__main__":
    run_pipeline(limit_per_sub=50)
