import os

import matplotlib
matplotlib.use("Agg")

from flask import Flask, render_template, request

import pandas as pd
import numpy as np
import librosa

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from rapidfuzz import process   # ✅ ADD THIS

app = Flask(__name__)

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "OUTPUTS")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

# ---------------- DATA ----------------
df = pd.read_csv("songs_clustered.csv")
df["song_lower"] = df["song_name"].astype(str).str.lower()

print("Dataset loaded!")

# ---------------- FEATURES ----------------
N_MFCC = 13

features_cols = (
    [f"mfcc_{i}" for i in range(1, N_MFCC + 1)] +
    [
        "tempo",
        "spectral_rolloff",
        "chroma",
        "spectral_centroid",
        "spectral_flatness"
    ]
)

existing_features = [c for c in features_cols if c in df.columns]

df[existing_features] = df[existing_features].fillna(df[existing_features].median())

# ---------------- MODEL ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[existing_features])

kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
df["cluster"] = kmeans.fit_predict(X_scaled)

# ---------------- AUDIO FEATURES ----------------
def extract_features(file_path):

    y, sr = librosa.load(file_path, duration=10, mono=True)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)

    tempo = librosa.beat.beat_track(y=y, sr=sr)[0]
    tempo = float(np.atleast_1d(tempo)[0])

    spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    chroma = float(np.mean(librosa.feature.chroma_stft(y=y, sr=sr)))
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    feature_vector = np.hstack([
        mfcc_mean,
        tempo,
        spectral_rolloff,
        chroma,
        spectral_centroid,
        spectral_flatness
    ])

    return np.array(feature_vector, dtype=np.float64).reshape(1, -1)

# ---------------- SMART MATCH (FIXED) ----------------
def find_best_match(song_name):

    song_name = song_name.lower().strip()

    match, score, _ = process.extractOne(
        song_name,
        df["song_lower"].values
    )

    if score < 70:
        return None

    return match

# ---------------- UNIFIED RECOMMENDER ----------------
def recommend_from_cluster(cluster, exclude_song=None, n=8):

    data = df[df["cluster"] == cluster]

    if exclude_song:
        data = data[data["song_lower"] != exclude_song.lower()]

    if data.empty:
        return []

    data = data.sample(n=min(n, len(data)))

    return [{"name": s} for s in data["song_name"].values]

# ---------------- DATASET FLOW ----------------
def process_dataset_song(song_name):

    best_match = find_best_match(song_name)

    if not best_match:
        return None, []

    cluster = df[df["song_lower"] == best_match]["cluster"].values[0]

    recs = recommend_from_cluster(cluster, exclude_song=best_match)

    return best_match, recs

# ---------------- UPLOAD FLOW ----------------
def process_uploaded_song(file_path):

    feat = extract_features(file_path)

    feat_scaled = scaler.transform(feat)

    cluster = kmeans.predict(feat_scaled)[0]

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

        # 🎤 UPLOAD
        if file and file.filename != "":

            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)

            _, recommendations = process_uploaded_song(file_path)

            message = f"Recommendations for uploaded song: {file.filename}"

        # 🎧 DATASET (NOW SMART SEARCH)
        elif song:

            match, recommendations = process_dataset_song(song)

            if recommendations:
                message = f"Recommendations for: {match}"
            else:
                message = "Song not found. Try uploading audio."

    return render_template(
        "index.html",
        recommendations=recommendations,
        message=message
    )

# ---------------- RUN ----------------
if __name__ == "__main__":
    print("App running at http://127.0.0.1:5000")
    app.run(debug=True)
    
