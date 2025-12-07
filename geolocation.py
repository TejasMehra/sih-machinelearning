# geolocation.py
import spacy
from geopy.geocoders import Nominatim
import pandas as pd
import time

# Load SpaCy English model
nlp = spacy.load("en_core_web_sm")

# Initialize geocoder
geolocator = Nominatim(user_agent="flood_dashboard")

def geocode_location(text):
    """
    Extract location from text and return lat, lon.
    """
    doc = nlp(text)
    lat, lon = None, None

    # Extract GPE/LOC entities
    locations = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC")]

    for loc in locations:
        try:
            # Query geocoder
            loc_obj = geolocator.geocode(f"{loc}, India", timeout=10)
            if loc_obj:
                lat, lon = loc_obj.latitude, loc_obj.longitude
                break  # Use first valid location
        except Exception:
            continue
        time.sleep(0.5)  # Avoid hitting Nominatim rate limit

    return lat, lon

def geocode_dataframe(df, column="text"):
    """
    Add 'lat' and 'lon' columns to a DataFrame using NLP geocoding.
    """
    df["lat"] = None
    df["lon"] = None

    for idx, row in df.iterrows():
        lat, lon = geocode_location(str(row[column]))
        df.at[idx, "lat"] = lat
        df.at[idx, "lon"] = lon

    # Drop rows where geocoding failed
    df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    return df
