import os
import sqlite3
import numpy as np
import pandas as pd
import librosa
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_FILE = os.path.join(BASE_DIR, "database", "instrument_search.db")

SR = 22050
DURATION = 3
SAMPLES = SR * DURATION


def add_mean_std(features, name, values):
    features[f"{name}_mean"] = float(np.mean(values))
    features[f"{name}_std"] = float(np.std(values))


def extract_feature_vector(file_path):
    y, sr = librosa.load(file_path, sr=SR, mono=True, duration=DURATION)

    if len(y) < SAMPLES:
        y = np.pad(y, (0, SAMPLES - len(y)))
    else:
        y = y[:SAMPLES]

    features = {}

    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    add_mean_std(features, "rms", rms)
    add_mean_std(features, "zcr", zcr)
    add_mean_std(features, "centroid", centroid)
    add_mean_std(features, "bandwidth", bandwidth)
    add_mean_std(features, "rolloff", rolloff)

    for i in range(contrast.shape[0]):
        add_mean_std(features, f"contrast_{i+1}", contrast[i])

    for i in range(mfcc.shape[0]):
        add_mean_std(features, f"mfcc_{i+1}", mfcc[i])

    for i in range(chroma.shape[0]):
        add_mean_std(features, f"chroma_{i+1}", chroma[i])

    return features


def main():
    query_file = input("Nhap duong dan file wav can tim kiem: ").strip().strip('"')

    if not os.path.exists(query_file):
        print("Khong tim thay file.")
        return

    print("Dang trich dac trung file truy van...")
    query_features = extract_feature_vector(query_file)

    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM audio_features", conn)
    conn.close()

    meta_cols = ["file_name", "instrument", "file_path"]
    feature_cols = [col for col in df.columns if col not in meta_cols]

    db_vectors = df[feature_cols].values
    query_vector = np.array([query_features[col] for col in feature_cols]).reshape(1, -1)

    similarities = cosine_similarity(query_vector, db_vectors)[0]
    df["similarity"] = similarities

    df = df[df["file_path"] != query_file]
    top5 = df.sort_values(by="similarity", ascending=False).head(5)

    print("\nTop 5 file giong nhat:")
    for i, (_, row) in enumerate(top5.iterrows(), start=1):
        print(f"{i}. {row['file_name']} | {row['instrument']} | similarity = {row['similarity']:.4f}")
        print(f"   Path: {row['file_path']}")


if __name__ == "__main__":
    main()