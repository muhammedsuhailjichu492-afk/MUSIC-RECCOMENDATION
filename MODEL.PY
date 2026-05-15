import os
import warnings
import numpy as np
import pandas as pd
import librosa

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestCentroid

import umap.umap_ as umap
from scipy import stats

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "OUTPUTS")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

print("=" * 60)
print("OUTPUT FOLDER READY")
print(OUTPUT_DIR)
print("=" * 60)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("songs_clustered.csv")
df["song_lower"] = df["song_name"].astype(str).str.lower()

print("Dataset Loaded Successfully!")

# ---------------- FEATURES ----------------
features_cols = [
    "mfcc_1","mfcc_2","mfcc_3","mfcc_4","mfcc_5",
    "tempo",
    "chroma",
    "spectral_centroid",
    "spectral_rolloff",
    "spectral_flatness"
]

existing_features = [c for c in features_cols if c in df.columns]

df[existing_features] = df[existing_features].fillna(df[existing_features].median())

X = df[existing_features]

# ---------------- SCALE ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Data Standardized Successfully!")

# ---------------- OUTLIERS ----------------
z_scores = np.abs(stats.zscore(X_scaled))
mask = (z_scores < 3).all(axis=1)

X_scaled = X_scaled[mask]
df = df[mask]

print("Outliers Removed Successfully!")

# ---------------- UMAP ----------------
umap_model = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    random_state=42
)

X_umap = umap_model.fit_transform(X_scaled)

print("UMAP Completed!")

# ---------------- DBSCAN ----------------
dbscan = DBSCAN(eps=0.7, min_samples=8)
labels = dbscan.fit_predict(X_umap)

df["cluster"] = labels

# remove noise
valid_mask = df["cluster"] != -1
df = df[valid_mask]
X_scaled = X_scaled[valid_mask]
X_umap = X_umap[valid_mask]

labels = df["cluster"].values

print("DBSCAN Clustering Completed!")

# ---------------- IMPORTANT FIX ----------------
# DBSCAN has no predict → we build a surrogate classifier
cluster_model = NearestCentroid()
cluster_model.fit(X_scaled, df["cluster"])

print("Cluster mapping model ready!")

# ---------------- AUDIO FEATURE EXTRACTION ----------------
def extract_features(file_path):

    y, sr = librosa.load(file_path, duration=10, mono=True)

    if y is None or len(y) == 0:
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5)
    mfcc_mean = np.mean(mfcc, axis=1)

    tempo = librosa.beat.beat_track(y=y, sr=sr)[0]
    tempo = float(np.atleast_1d(tempo)[0])

    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=y))

    return np.hstack([
        mfcc_mean,
        tempo,
        chroma,
        spectral_centroid,
        spectral_rolloff,
        spectral_flatness
    ]).reshape(1, -1)

# ---------------- RECOMMENDER ----------------
def recommend_from_cluster(cluster, exclude=None, n=10):

    data = df[df["cluster"] == cluster]

    if exclude:
        data = data[data["song_lower"] != exclude.lower()]

    if data.empty:
        return []

    data = data.sample(n=min(n, len(data)))

    return [{"name": r} for r in data["song_name"].values]

# ---------------- DATASET FLOW ----------------
def recommend_dataset(song_name):

    song_name = song_name.lower().strip()

    if song_name not in df["song_lower"].values:
        return None, []

    cluster = df[df["song_lower"] == song_name]["cluster"].values[0]

    recs = recommend_from_cluster(cluster, exclude=song_name)

    return song_name, recs

# ---------------- UPLOAD FLOW ----------------
def recommend_uploaded(file_path):

    feat = extract_features(file_path)

    if feat is None:
        return None, []

    feat_scaled = scaler.transform(feat)

    cluster = cluster_model.predict(feat_scaled)[0]

    recs = recommend_from_cluster(cluster)

    return "Uploaded Song", recs

# ---------------- FLASK ----------------
@app.route("/", methods=["GET", "POST"])
def home():

    recommendations = []
    message = ""

    if request.method == "POST":

        song = request.form.get("song")
        file = request.files.get("file")

        # 🎤 UPLOAD FLOW
        if file and file.filename != "":

            file_path = os.path.join(UPLOAD_DIR, file.filename)
            file.save(file_path)

            _, recommendations = recommend_uploaded(file_path)

            message = f"Recommendations for uploaded song: {file.filename}"

        # 🎧 DATASET FLOW
        elif song:

            match, recommendations = recommend_dataset(song)

            if recommendations:
                message = f"Recommendations for: {match}"
            else:
                message = "Song not found in dataset!"

    return render_template(
        "index.html",
        recommendations=recommendations,
        message=message
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    print("=" * 60)
    print("MUSIC RECOMMENDATION SYSTEM RUNNING")
    print("=" * 60)

    app.run(debug=True, use_reloader=False)