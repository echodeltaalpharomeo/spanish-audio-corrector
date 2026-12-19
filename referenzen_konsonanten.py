# referenzen_konsonanten.py
# Mide los tres fenómenos consonánticos (rr, h muda, s final) en los
# clips de los hablantes nativos y guarda la distribución en
# referenz_konsonanten.csv. Con esa tabla se calibran los umbrales
# provisionales de consonantes.py.

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from consonantes import (has_double_r, starts_with_mute_h, ends_with_s,
                         count_closures, onset_periodicity, tail_zcr)

SR = 16000


def load_16k(file_path):
    # Carga el audio en mono y lo remuestrea a 16 kHz.
    audio, sr = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr)
    return audio


refs = pd.read_csv("referenzen.csv")
times = pd.read_csv("referenz_zeiten.csv")
folder_of = dict(zip(refs["path"], refs["ordner"]))

# Caché: cada clip se carga una sola vez.
audio_cache = {}


def audio_of(path):
    if path not in audio_cache:
        audio_cache[path] = load_16k(f"{folder_of[path]}/{path}")
    return audio_cache[path]


rows = []

for _, row in times.iterrows():
    path = row["path"]
    if path not in folder_of:
        continue
    word = str(row["wort"])
    audio = audio_of(path)

    # Fragmento de la palabra según los tiempos de Vosk.
    start = int(row["start"] * SR)
    end = int(row["ende"] * SR)
    word_audio = audio[start:end]
    if len(word_audio) < 200:
        continue

    entry = {"path": path, "ordner": folder_of[path], "wort": word}

    if has_double_r(word):
        entry["closures"] = count_closures(word_audio)
    if starts_with_mute_h(word):
        entry["periodicity"] = round(onset_periodicity(word_audio), 3)
    if ends_with_s(word):
        entry["zcr"] = round(tail_zcr(word_audio), 3)

    if len(entry) > 3:
        rows.append(entry)

data = pd.DataFrame(rows)
data.to_csv("referenz_konsonanten.csv", index=False)
print("Palabras analizadas:", len(data))

if "closures" in data:
    print("\nrr (cierres):")
    print(data["closures"].describe())
if "periodicity" in data:
    print("\nh inicial (periodicidad):")
    print(data["periodicity"].describe())
if "zcr" in data:
    print("\ns final (tasa de cruces por cero):")
    print(data["zcr"].describe())
