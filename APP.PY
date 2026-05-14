# =========================================================
# MUSIC RECOMMENDATION SYSTEM
# UPDATED WORKING app.py
# WITHOUT KALEIDO ERRORS
# =========================================================

import os

from flask import Flask, render_template, request

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

# =========================================================
# CREATE OUTPUT FOLDER
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "OUTPUTS")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("OUTPUT FOLDER CREATED")
print(OUTPUT_DIR)
print("=" * 60)

# =========================================================
# LOAD DATASET
# =========================================================

DATASET_PATH = "songs_clustered.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset Loaded Successfully!")

print(df.columns.tolist())

# =========================================================
# LOWERCASE SONG NAMES
# =========================================================

df["song_lower"] = df["song_name"].astype(str).str.lower()

# =========================================================
# FEATURE COLUMNS
# =========================================================

features_cols = [
    'mfcc_1',
    'mfcc_2',
    'mfcc_3',
    'mfcc_4',
    'mfcc_5',
    'mfcc_6',
    'mfcc_7',
    'mfcc_8',
    'mfcc_9',
    'mfcc_10',
    'mfcc_11',
    'mfcc_12',
    'mfcc_13',
    'mfcc_14',
    'mfcc_15',
    'mfcc_16',
    'mfcc_17',
    'mfcc_18',
    'mfcc_19',
    'mfcc_20',
    'tempo',
    'spectral_rolloff',
    'chroma',
    'spectral_centroid',
    'spectral_flatness'
]

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

existing_features = [
    col for col in features_cols
    if col in df.columns
]

df[existing_features] = df[existing_features].fillna(
    df[existing_features].median()
)

# =========================================================
# STANDARDIZATION
# =========================================================

X = df[existing_features]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Data Standardized Successfully!")

# =========================================================
# PCA
# =========================================================

pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(X_scaled)

print("PCA Applied Successfully!")

# =========================================================
# VISUALIZATION 1
# CLUSTER DISTRIBUTION
# =========================================================

plt.figure(figsize=(10, 5))

sns.countplot(x=df['cluster'])

plt.title("Cluster Distribution")

cluster_image_path = os.path.join(
    OUTPUT_DIR,
    "cluster_distribution.png"
)

plt.savefig(cluster_image_path)

plt.close()

print(f"IMAGE SAVED: {cluster_image_path}")

# =========================================================
# VISUALIZATION 2
# PCA SCATTER PLOT
# =========================================================

plt.figure(figsize=(10, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df["cluster"],
    cmap='viridis'
)

plt.title("Song Cluster Visualization")

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.colorbar(scatter)

pca_scatter_path = os.path.join(
    OUTPUT_DIR,
    "song_clusters_scatter.png"
)

plt.savefig(pca_scatter_path)

plt.close()

print(f"IMAGE SAVED: {pca_scatter_path}")

# =========================================================
# VISUALIZATION 3
# TEMPO VS CHROMA
# =========================================================

if 'tempo' in df.columns and 'chroma' in df.columns:

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x='tempo',
        y='chroma',
        hue='cluster',
        palette='viridis'
    )

    plt.title("Tempo vs Chroma")

    tempo_path = os.path.join(
        OUTPUT_DIR,
        "tempo_vs_chroma.png"
    )

    plt.savefig(tempo_path)

    plt.close()

    print(f"IMAGE SAVED: {tempo_path}")

# =========================================================
# VISUALIZATION 4
# FEATURE CORRELATION HEATMAP
# =========================================================

plt.figure(figsize=(16, 10))

corr = df[existing_features].corr()

sns.heatmap(
    corr,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

heatmap_path = os.path.join(
    OUTPUT_DIR,
    "feature_correlation_heatmap.png"
)

plt.savefig(heatmap_path)

plt.close()

print(f"IMAGE SAVED: {heatmap_path}")

# =========================================================
# VISUALIZATION 5
# TEMPO DISTRIBUTION
# =========================================================

if 'tempo' in df.columns:

    plt.figure(figsize=(10, 5))

    sns.histplot(
        df["tempo"],
        bins=30,
        kde=True
    )

    plt.title("Tempo Distribution")

    histogram_path = os.path.join(
        OUTPUT_DIR,
        "tempo_distribution.png"
    )

    plt.savefig(histogram_path)

    plt.close()

    print(f"IMAGE SAVED: {histogram_path}")

# =========================================================
# VISUALIZATION 6
# MFCC AUDIO FINGERPRINT
# =========================================================

mfcc_columns = [
    col for col in df.columns
    if "mfcc_" in col
]

if len(mfcc_columns) > 0:

    sample_song = df.iloc[0]

    mfcc_values = sample_song[mfcc_columns].values

    plt.figure(figsize=(12, 5))

    plt.plot(mfcc_columns, mfcc_values)

    plt.title("MFCC Audio Fingerprint")

    plt.xticks(rotation=45)

    mfcc_path = os.path.join(
        OUTPUT_DIR,
        "mfcc_audio_fingerprint.png"
    )

    plt.savefig(mfcc_path)

    plt.close()

    print(f"IMAGE SAVED: {mfcc_path}")

# =========================================================
# VISUALIZATION 7
# FEATURE PAIRPLOT
# =========================================================

pairplot_cols = []

for col in [
    "tempo",
    "chroma",
    "spectral_rolloff",
    "spectral_centroid",
    "cluster"
]:
    if col in df.columns:
        pairplot_cols.append(col)

if len(pairplot_cols) >= 3:

    pairplot = sns.pairplot(
        df[pairplot_cols],
        hue="cluster"
    )

    pairplot_path = os.path.join(
        OUTPUT_DIR,
        "feature_pairplot.png"
    )

    pairplot.savefig(pairplot_path)

    plt.close()

    print(f"IMAGE SAVED: {pairplot_path}")

# =========================================================
# VISUALIZATION 8
# SILHOUETTE SCORE ANALYSIS
# =========================================================

k_values = []

scores = []

for k in range(2, 15):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    k_values.append(k)

    scores.append(score)

plt.figure(figsize=(10, 5))

plt.plot(
    k_values,
    scores,
    marker='o'
)

plt.xlabel("Number of Clusters")

plt.ylabel("Silhouette Score")

plt.title("Silhouette Score Analysis")

silhouette_path = os.path.join(
    OUTPUT_DIR,
    "silhouette_analysis.png"
)

plt.savefig(silhouette_path)

plt.close()

print(f"IMAGE SAVED: {silhouette_path}")

# =========================================================
# RECOMMENDATION FUNCTION
# =========================================================

def recommend(song_name, n_recommendations=10):

    song_name = song_name.lower().strip()

    if song_name not in df["song_lower"].values:

        return []

    cluster = df[
        df["song_lower"] == song_name
    ]["cluster"].values[0]

    rec_df = df[
        (df["cluster"] == cluster) &
        (df["song_lower"] != song_name)
    ][["song_name"]].head(n_recommendations)

    recommendations = []

    for _, row in rec_df.iterrows():

        recommendations.append({
            "name": row["song_name"]
        })

    return recommendations

# =========================================================
# HOME PAGE
# =========================================================

@app.route('/', methods=['GET', 'POST'])

def home():

    recommendations = []

    message = ""

    if request.method == 'POST':

        song_name = request.form['song'].lower().strip()

        if song_name in df['song_lower'].values:

            recommendations = recommend(song_name)

            message = (
                f"Recommendations for: "
                f"{request.form['song'].strip()}"
            )

        else:

            message = "Song not found in dataset!"

    return render_template(
        'index.html',
        recommendations=recommendations,
        message=message
    )

# =========================================================
# RUN APP
# =========================================================

if __name__ == '__main__':

    print("=" * 60)
    print("ALL OUTPUT IMAGES SAVED INSIDE OUTPUTS FOLDER")
    print("=" * 60)

    app.run(debug=True)

