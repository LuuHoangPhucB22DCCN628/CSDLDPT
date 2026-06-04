import cgi
import json
import mimetypes
import os
import sqlite3
import tempfile
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DB_FILE = os.path.join(BASE_DIR, "database", "instrument_search.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

HOST = "127.0.0.1"
PORT = 8080
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
SR = 22050
DURATION = 3
SAMPLES = SR * DURATION


HTML_PAGE = r"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Instrument Search</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #17202a;
      --muted: #637083;
      --line: #d8dee8;
      --panel: #ffffff;
      --soft: #f3f6f9;
      --accent: #0f766e;
      --accent-dark: #115e59;
      --warn: #9f1239;
      --gold: #b7791f;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      color: var(--ink);
      background:
        linear-gradient(135deg, rgba(15, 118, 110, .12), transparent 34%),
        linear-gradient(225deg, rgba(183, 121, 31, .12), transparent 32%),
        #eef3f7;
    }

    .shell {
      min-height: 100vh;
      display: grid;
      grid-template-columns: minmax(280px, 420px) minmax(0, 1fr);
      gap: 24px;
      padding: 28px;
    }

    .sidebar,
    .results {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 14px 40px rgba(26, 39, 56, .08);
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      min-height: calc(100vh - 56px);
      overflow: hidden;
    }

    .brand {
      padding: 24px 24px 18px;
      border-bottom: 1px solid var(--line);
    }

    h1 {
      margin: 0;
      font-size: 28px;
      line-height: 1.1;
      letter-spacing: 0;
    }

    .subtitle {
      margin: 10px 0 0;
      color: var(--muted);
      line-height: 1.5;
    }

    .drop-zone {
      margin: 24px;
      border: 2px dashed #a9b7c7;
      background: var(--soft);
      border-radius: 8px;
      min-height: 270px;
      display: grid;
      place-items: center;
      text-align: center;
      padding: 22px;
      transition: border-color .16s ease, background .16s ease, transform .16s ease;
      cursor: pointer;
    }

    .drop-zone.dragging {
      border-color: var(--accent);
      background: #e4f3ef;
      transform: translateY(-2px);
    }

    .note {
      margin: 0;
      color: var(--muted);
      line-height: 1.45;
    }

    .upload-icon {
      width: 74px;
      height: 74px;
      margin: 0 auto 18px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      background: #d9ebe7;
      color: var(--accent-dark);
      font-size: 38px;
      font-weight: 700;
    }

    .file-name {
      margin-top: 14px;
      font-weight: 700;
      overflow-wrap: anywhere;
    }

    input[type="file"] {
      position: absolute;
      inline-size: 1px;
      block-size: 1px;
      opacity: 0;
      pointer-events: none;
    }

    .actions {
      display: flex;
      gap: 10px;
      padding: 0 24px 24px;
    }

    button {
      border: 0;
      border-radius: 6px;
      min-height: 42px;
      padding: 0 16px;
      font-weight: 700;
      cursor: pointer;
    }

    .primary {
      background: var(--accent);
      color: #fff;
      flex: 1;
    }

    .primary:hover { background: var(--accent-dark); }
    .primary:disabled { background: #95a3b3; cursor: wait; }

    .secondary {
      background: #e8edf3;
      color: var(--ink);
    }

    .status {
      margin: auto 24px 24px;
      padding: 12px 14px;
      min-height: 46px;
      border: 1px solid var(--line);
      border-radius: 8px;
      color: var(--muted);
      line-height: 1.35;
      background: #fafbfd;
    }

    .status.error {
      color: var(--warn);
      border-color: #fecdd3;
      background: #fff1f2;
    }

    .results {
      min-height: calc(100vh - 56px);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }

    .results-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 18px;
      padding: 22px 24px;
      border-bottom: 1px solid var(--line);
    }

    h2 {
      margin: 0;
      font-size: 22px;
      line-height: 1.2;
      letter-spacing: 0;
    }

    .count {
      color: var(--muted);
      white-space: nowrap;
    }

    .empty {
      flex: 1;
      display: grid;
      place-items: center;
      padding: 32px;
      color: var(--muted);
      text-align: center;
      line-height: 1.5;
    }

    .list {
      display: grid;
      gap: 0;
      overflow: auto;
    }

    .item {
      display: grid;
      grid-template-columns: 54px minmax(0, 1fr) minmax(130px, 190px);
      gap: 16px;
      align-items: center;
      padding: 18px 24px;
      border-bottom: 1px solid var(--line);
    }

    .rank {
      width: 42px;
      height: 42px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      background: #edf7f5;
      color: var(--accent-dark);
      font-weight: 800;
    }

    .title {
      margin: 0;
      font-weight: 800;
      overflow-wrap: anywhere;
    }

    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 8px;
      color: var(--muted);
      font-size: 14px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      min-height: 24px;
      padding: 0 8px;
      border-radius: 999px;
      background: #eef2f6;
      color: #344255;
      font-size: 13px;
      font-weight: 700;
      text-transform: uppercase;
    }

    .score {
      text-align: right;
    }

    .score strong {
      display: block;
      font-size: 24px;
      color: var(--gold);
      line-height: 1.1;
    }

    audio {
      width: 100%;
      height: 36px;
      margin-top: 10px;
    }

    @media (max-width: 900px) {
      .shell {
        grid-template-columns: 1fr;
        padding: 14px;
      }

      .sidebar,
      .results {
        min-height: auto;
      }

      .item {
        grid-template-columns: 42px minmax(0, 1fr);
      }

      .score {
        grid-column: 2;
        text-align: left;
      }
    }
  </style>
</head>
<body>
  <main class="shell">
    <section class="sidebar">
      <div class="brand">
        <h1>Instrument Search</h1>
        <p class="subtitle">Keo tha file WAV hoac MP3 vao day de tim 5 am thanh giong nhat trong database.</p>
      </div>

      <label class="drop-zone" id="dropZone" for="fileInput">
        <div>
          <div class="upload-icon">+</div>
          <p class="note"><strong>Tha file WAV/MP3</strong><br>hoac bam de chon file tu o cung.</p>
          <div class="file-name" id="fileName">Chua chon file</div>
        </div>
      </label>
      <input id="fileInput" type="file">

      <div class="actions">
        <button class="primary" id="searchBtn" disabled>Tim kiem</button>
        <button class="secondary" id="clearBtn" type="button">Xoa</button>
      </div>

      <div class="status" id="status">San sang nhan file.</div>
    </section>

    <section class="results">
      <div class="results-head">
        <h2>Ket qua gan nhat</h2>
        <div class="count" id="count">0 ket qua</div>
      </div>
      <div class="empty" id="empty">Ket qua se hien thi tai day sau khi tim kiem.</div>
      <div class="list" id="resultsList" hidden></div>
    </section>
  </main>

  <script>
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');
    const searchBtn = document.getElementById('searchBtn');
    const clearBtn = document.getElementById('clearBtn');
    const statusBox = document.getElementById('status');
    const resultsList = document.getElementById('resultsList');
    const empty = document.getElementById('empty');
    const count = document.getElementById('count');
    let selectedFile = null;

    function setStatus(text, isError = false) {
      statusBox.textContent = text;
      statusBox.classList.toggle('error', isError);
    }

    function selectFile(file) {
      if (!file) return;
      selectedFile = file;
      fileName.textContent = file.name;
      searchBtn.disabled = false;
      setStatus('Da chon: ' + file.name);
    }

    function resetView() {
      selectedFile = null;
      fileInput.value = '';
      fileName.textContent = 'Chua chon file';
      searchBtn.disabled = true;
      resultsList.hidden = true;
      resultsList.innerHTML = '';
      empty.hidden = false;
      count.textContent = '0 ket qua';
      setStatus('San sang nhan file.');
    }

    function renderResults(items) {
      resultsList.innerHTML = '';
      items.forEach((item, index) => {
        const row = document.createElement('article');
        row.className = 'item';
        const score = Number(item.similarity || 0);
        const audio = item.audio_url
          ? '<audio controls preload="none" src="' + item.audio_url + '"></audio>'
          : '';
        row.innerHTML = `
          <div class="rank">${index + 1}</div>
          <div>
            <p class="title">${escapeHtml(item.file_name)}</p>
            <div class="meta">
              <span class="pill">${escapeHtml(item.instrument)}</span>
              <span>${escapeHtml(item.file_path || '')}</span>
            </div>
            ${audio}
          </div>
          <div class="score">
            <strong>${score.toFixed(4)}</strong>
            <span>similarity</span>
          </div>
        `;
        resultsList.appendChild(row);
      });
      empty.hidden = items.length > 0;
      resultsList.hidden = items.length === 0;
      count.textContent = items.length + ' ket qua';
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
    }

    fileInput.addEventListener('change', () => selectFile(fileInput.files[0]));

    ['dragenter', 'dragover'].forEach(eventName => {
      dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropZone.classList.add('dragging');
      });
    });

    ['dragleave', 'drop'].forEach(eventName => {
      dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropZone.classList.remove('dragging');
      });
    });

    dropZone.addEventListener('drop', (event) => selectFile(event.dataTransfer.files[0]));
    clearBtn.addEventListener('click', resetView);

    searchBtn.addEventListener('click', async () => {
      if (!selectedFile) return;
      const lowerName = selectedFile.name.toLowerCase();
      if (!lowerName.endsWith('.wav') && !lowerName.endsWith('.mp3')) {
        setStatus('Vui long chon file .wav hoac .mp3.', true);
        return;
      }

      const formData = new FormData();
      formData.append('audio', selectedFile);
      searchBtn.disabled = true;
      setStatus('Dang trich dac trung va so sanh...');

      try {
        const response = await fetch('/search', { method: 'POST', body: formData });
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.error || 'Khong tim kiem duoc.');
        }
        renderResults(payload.results || []);
        setStatus('Hoan tat. Da tim thay ' + (payload.results || []).length + ' ket qua.');
      } catch (error) {
        setStatus(error.message, true);
      } finally {
        searchBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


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
        add_mean_std(features, f"contrast_{i + 1}", contrast[i])

    for i in range(mfcc.shape[0]):
        add_mean_std(features, f"mfcc_{i + 1}", mfcc[i])

    for i in range(chroma.shape[0]):
        add_mean_std(features, f"chroma_{i + 1}", chroma[i])

    return features


def find_local_audio(instrument, file_name):
    folder = os.path.join(DATASET_DIR, str(instrument))
    if not os.path.isdir(folder):
        return None

    for root, _, files in os.walk(folder):
        if file_name in files:
            path = os.path.abspath(os.path.join(root, file_name))
            dataset_root = os.path.abspath(DATASET_DIR)
            if path.startswith(dataset_root + os.sep):
                return path
    return None


def find_similar_audio(query_path, original_name):
    if not os.path.exists(DB_FILE):
        raise RuntimeError("Chua co database. Hay chay scripts/create_database.py truoc.")

    query_features = extract_feature_vector(query_path)

    conn = sqlite3.connect(DB_FILE)
    try:
        df = pd.read_sql_query("SELECT * FROM audio_features", conn)
    finally:
        conn.close()

    if df.empty:
        return []

    meta_cols = {"file_name", "instrument", "file_path"}
    feature_cols = [col for col in df.columns if col not in meta_cols]
    missing = [col for col in feature_cols if col not in query_features]
    if missing:
        raise RuntimeError("Feature cua file tai len khong khop database.")

    db_vectors = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    query_vector = np.array([query_features[col] for col in feature_cols], dtype=float).reshape(1, -1)

    df["similarity"] = cosine_similarity(query_vector, db_vectors)[0]
    df = df[df["file_name"] != original_name]
    top5 = df.sort_values(by="similarity", ascending=False).head(5)

    results = []
    for _, row in top5.iterrows():
        local_path = find_local_audio(row["instrument"], row["file_name"])
        audio_url = None
        display_path = row.get("file_path", "")
        if local_path:
            display_path = local_path
            audio_url = (
                "/audio?instrument="
                + quote(str(row["instrument"]))
                + "&file="
                + quote(str(row["file_name"]))
            )

        results.append(
            {
                "file_name": str(row["file_name"]),
                "instrument": str(row["instrument"]),
                "file_path": str(display_path),
                "similarity": float(row["similarity"]),
                "audio_url": audio_url,
            }
        )
    return results


class SearchHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html(HTML_PAGE)
            return
        if parsed.path == "/audio":
            self.send_audio(parsed.query)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        if urlparse(self.path).path != "/search":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        try:
            self.handle_search()
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def handle_search(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise RuntimeError("Khong co file duoc tai len.")
        if content_length > MAX_UPLOAD_BYTES:
            raise RuntimeError("File qua lon. Gioi han la 50MB.")

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(content_length),
            },
        )
        file_item = form["audio"] if "audio" in form else None
        if file_item is None or not file_item.filename:
            raise RuntimeError("Vui long chon file WAV hoac MP3.")

        original_name = os.path.basename(file_item.filename)
        if not original_name.lower().endswith((".wav", ".mp3")):
            raise RuntimeError("Chi ho tro file .wav hoac .mp3.")

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        tmp_name = f"{uuid.uuid4().hex}_{original_name}"
        tmp_path = os.path.join(UPLOAD_DIR, tmp_name)

        with open(tmp_path, "wb") as output:
            while True:
                chunk = file_item.file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)

        try:
            results = find_similar_audio(tmp_path, original_name)
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        self.send_json({"results": results})

    def send_audio(self, query):
        params = parse_qs(query)
        instrument = params.get("instrument", [""])[0]
        file_name = params.get("file", [""])[0]
        local_path = find_local_audio(instrument, file_name)

        if not local_path or not os.path.exists(local_path):
            self.send_error(HTTPStatus.NOT_FOUND, "Audio not found")
            return

        content_type = mimetypes.guess_type(local_path)[0] or "audio/wav"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(os.path.getsize(local_path)))
        self.end_headers()
        with open(local_path, "rb") as audio_file:
            while True:
                chunk = audio_file.read(1024 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def send_html(self, html):
        data = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        print(f"{self.address_string()} - {format % args}")


def main():
    server = ThreadingHTTPServer((HOST, PORT), SearchHandler)
    print(f"Mo trinh duyet tai: http://{HOST}:{PORT}")
    print("Nhan Ctrl+C de dung server.")
    server.serve_forever()


if __name__ == "__main__":
    main()
