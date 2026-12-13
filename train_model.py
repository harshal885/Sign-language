"""OPTIONAL deep-learning path (not required by the web app, which trains k-NN in the browser).
Trains a small Keras MLP on the samples stored in SQLite and exports TensorFlow Lite.
Requires: pip install tensorflow numpy.  NOTE: provided as a template; verify on your own data."""
import json, sqlite3, sys
import numpy as np
import tensorflow as tf

db = sys.argv[1] if len(sys.argv) > 1 else "../backend/gesturetype.db"
rows = sqlite3.connect(db).execute("SELECT label, vec FROM samples").fetchall()
labels = sorted({r[0] for r in rows}); idx = {l: i for i, l in enumerate(labels)}
X = np.array([json.loads(r[1]) for r in rows], dtype="float32"); y = np.array([idx[r[0]] for r in rows])
p = np.random.permutation(len(X)); X, y = X[p], y[p]; cut = int(0.8 * len(X))
model = tf.keras.Sequential([tf.keras.layers.Input((63,)), tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dropout(0.2),
                             tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(len(labels), activation="softmax")])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X[:cut], y[:cut], validation_data=(X[cut:], y[cut:]), epochs=40, batch_size=32)
open("labels.json", "w").write(json.dumps(labels))
open("gesture_mlp.tflite", "wb").write(tf.lite.TFLiteConverter.from_keras_model(model).convert())
print("saved gesture_mlp.tflite and labels.json for", len(labels), "gestures")
