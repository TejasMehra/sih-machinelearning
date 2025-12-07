# app.py
import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from sklearn.cluster import DBSCAN
import numpy as np
import math
import html

# ============================================
# Load dataset
# ============================================
@st.cache_data
def load_data():
    df = pd.read_csv("processed_posts.csv")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    return df

df = load_data()

# ============================================
# Page Setup
# ============================================
st.set_page_config(page_title="Flood Map Dashboard", layout="wide")
st.title("🌊 Flood Map Dashboard")
st.markdown("All posts shown as pinpoints with DBSCAN hotspots overlay.")
st.divider()

# ============================================
# Map Visualization + DBSCAN Hotspots
# ============================================
if not df.empty:
    base_lat, base_lon = df["lat"].mean(), df["lon"].mean()
    m = folium.Map(location=[base_lat, base_lon], zoom_start=5, tiles="cartodbpositron")

    # Plot individual posts
    for _, row in df.iterrows():
        popup_items = [
            f"<b>Subreddit:</b> {row.get('subreddit','')}",
            f"<b>Text:</b> {html.escape(str(row.get('text',''))[:200])}...",
        ]
        if pd.notnull(row.get("date")):
            popup_items.append(f"<b>Date:</b> {row['date']}")
        if pd.notnull(row.get("url")):
            popup_items.append(f"<a href='{row['url']}' target='_blank'>🔗 Source</a>")

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=5,
            color="#1f78b4",
            fill=True,
            fill_opacity=0.9,
            popup=folium.Popup("<br>".join(popup_items), max_width=350),
        ).add_to(m)

    # DBSCAN clustering
    coords_rad = np.radians(df[["lat", "lon"]].values)
    eps_km = 50  # radius in km
    eps_rad = eps_km / 6371.0088
    db = DBSCAN(eps=eps_rad, min_samples=3, metric="haversine")
    labels = db.fit_predict(coords_rad)
    df["cluster"] = labels

    # Overlay cluster circles
    for cid in sorted([c for c in set(labels) if c != -1]):
        g = df[df["cluster"] == cid]
        center_lat = g["lat"].mean()
        center_lon = g["lon"].mean()

        # Approximate cluster radius
        def haversine_km(lat1, lon1, lat2, lon2):
            R = 6371.0088
            dlat = math.radians(lat2 - lat1)
            dlon = math.radians(lon2 - lon1)
            a = (math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) *
                 math.cos(math.radians(lat2)) * math.sin(dlon/2)**2)
            return 2*R*math.asin(math.sqrt(a))

        radius_km = max([haversine_km(center_lat, center_lon, row["lat"], row["lon"]) for _, row in g.iterrows()])

        folium.Circle(
            location=[center_lat, center_lon],
            radius=max(250, radius_km*1000),
            color="#d62728",
            fill=True,
            fill_opacity=0.12,
            popup=folium.Popup(
                f"<b>Hotspot #{cid}</b><br>"
                f"Reports: {len(g)}",
                max_width=350
            )
        ).add_to(m)

    # Render map full width
    st_folium(m, width=1400, height=700)

else:
    st.warning("No posts to display!")
