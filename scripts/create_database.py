import os
import sqlite3
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_FILE = os.path.join(BASE_DIR, "features", "audio_features.csv")
DB_DIR = os.path.join(BASE_DIR, "database")
DB_FILE = os.path.join(DB_DIR, "instrument_search.db")


def main():
    os.makedirs(DB_DIR, exist_ok=True)

    df = pd.read_csv(FEATURES_FILE)

    conn = sqlite3.connect(DB_FILE)
    df.to_sql("audio_features", conn, if_exists="replace", index=False)

    cursor = conn.cursor()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_instrument ON audio_features(instrument)")
    conn.commit()
    conn.close()

    print(f"Da tao CSDL tai: {DB_FILE}")
    print(f"So dong du lieu: {len(df)}")
    print(f"So cot: {len(df.columns)}")


if __name__ == "__main__":
    main()