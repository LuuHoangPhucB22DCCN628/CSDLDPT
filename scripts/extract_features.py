import os
import numpy as np
import pandas as pd
import librosa

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "features")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "audio_features.csv")

INSTRUMENT_FOLDERS = ["cel", "vio", "gac"]
SR = 22050
DURATION = 3
SAMPLES = SR * DURATION


def add_mean_std(features, name, values):
    features[f"{name}_mean"] = float(np.mean(values))
    features[f"{name}_std"] = float(np.std(values))


def extract_feature_vector(file_path):
    try:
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

    except Exception as e:
        print(f"Lỗi file {file_path}: {e}")
        return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []

    for instrument in INSTRUMENT_FOLDERS:
        folder_path = os.path.join(DATASET_DIR, instrument)

        if not os.path.exists(folder_path):
            print(f"Không tìm thấy thư mục: {folder_path}")
            continue

        print(f"Đang xử lý: {instrument}")

        for root, _, files in os.walk(folder_path):
            for file_name in files:
                if file_name.lower().endswith(".wav"):
                    file_path = os.path.join(root, file_name)
                    feats = extract_feature_vector(file_path)

                    if feats is not None:
                        row = {
                            "file_name": file_name,
                            "instrument": instrument,
                            "file_path": file_path
                        }
                        row.update(feats)
                        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\nĐã lưu file: {OUTPUT_FILE}")
    print(f"Tổng số file đã xử lý: {len(df)}")


if __name__ == "__main__":
    main()