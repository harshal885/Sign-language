# GestureType — Vision-Based Sign Language Translation for Technical STEM Vocabulary

Flask + SQLite backend, React + Tailwind frontend, MediaPipe Hands for landmarks, k-NN classifier trained on landmark vectors.

## Honest scope
* **Demo baseline (rule-based, not trained):** finger-count digits 0–5 work out of the box.
* **Everything else (A–Z, symbols, STEM words) is recognised by a model you train** in *Learning Center → Record samples* (40 frames per sign). No public STEM-sign dataset is bundled, so no accuracy is claimed for untrained signs.
* Unsupported / low-confidence signs are reported as such, never guessed.

## Folder structure
```
GestureType/
├─ backend/app.py            Flask REST API + SQLite (history, samples) + static hosting
├─ backend/requirements.txt
├─ frontend/index.html       Shell, theme (dark/light), Tailwind (CDN)
├─ frontend/classifier.js    Features, rule baseline, k-NN, stabiliser, STEM vocabulary
├─ frontend/app.js           React app: 6 pages, camera hook, TTS, storage
├─ dataset/                  Sample format (JSON + CSV)
├─ ml/train_model.py         Optional Keras MLP -> TFLite (template, untested here)
└─ tests/                    test_classifier.js, test_api.py
```
## Install & run
```bash
cd GestureType/backend
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                        # open http://localhost:5000
```
Needs internet on first load (React, Tailwind, MediaPipe wasm + hand model are fetched from CDNs). Use Chrome/Edge/Safari.
**Phone/tablet:** camera access requires HTTPS → `python app.py --https`, then open `https://<PC-IP>:5000` and accept the self-signed certificate warning.

## Using it
1. Learning Center → pick a gesture → *Start Camera* → *Record samples* (move the hand slightly) → *Practice test*.
2. Live Translator → *Start Camera* → hold a sign ~0.4 s to add it to the text → Save / Speak.
3. Train and use the same hand (left/right) and similar camera angle for best accuracy.

## Dataset format
Each sample is 63 floats: 21 MediaPipe landmarks × (x,y,z), wrist-centred and divided by the wrist→middle-MCP distance (`features()` in `classifier.js`).
`dataset/sample_dataset.json` (**synthetic**, format demo only) can be POSTed to `/api/samples`; `sample_dataset.csv` shows the column layout `label,category,x0,y0,z0,…,z20`.

## API
`GET/POST /api/history`, `DELETE /api/history[/<id>]`, `GET/POST/DELETE /api/samples[?label=]`, `GET /api/stats`, `GET /api/health`.

## Testing & debugging
```bash
node tests/test_classifier.js     # baseline, k-NN, stabiliser (synthetic landmarks)
python tests/test_api.py          # REST API on a temp DB
```
* Camera blocked → allow it in browser site settings; on non-localhost it must be HTTPS.
* Model doesn't load → check internet / ad-blocker for `cdn.jsdelivr.net` and `storage.googleapis.com`.
* Wrong predictions → record more samples (≥40 per sign, vary distance/angle); lower/raise the confidence slider; tune `KNN(k, maxDist)`.
* Backend offline → app falls back to browser localStorage automatically.
* Not tested by the author's sandbox: live webcam + MediaPipe in a real browser (no camera/network there). Please run the checklist above on your machine.
