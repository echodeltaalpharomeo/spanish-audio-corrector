# analysis_core.py
# Núcleo de análisis del corrector de pronunciación.
# Transcribe una grabación con Vosk, mide los formantes F1 y F2
# con Praat (parselmouth) y los compara con los valores de referencia
# de hablantes nativos (referenz_vokale.csv).

import json
import re
import numpy as np
import pandas as pd
import parselmouth as psm
import soundfile as sf
from scipy.signal import resample_poly
from vosk import Model, KaldiRecognizer, SetLogLevel
from difflib import SequenceMatcher
from consonantes import check_word

SetLogLevel(-1)
_model = None


def get_model():
    # Carga el modelo de Vosk una sola vez y lo reutiliza.
    global _model
    if _model is None:
        _model = Model("vosk-model-small-es-0.42")
    return _model


def load_16k(file_path):
    # Carga el audio, lo convierte a mono y lo remuestrea a 16 kHz.
    audio, sr = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr)
    return audio


def vowel_in_word(word):
    # Devuelve la vocal si la palabra contiene exactamente una vocal,
    # si no devuelve None. Las tildes cuentan como la vocal base.
    word = word.lower()
    plain = word.replace("á", "a").replace("é", "e").replace("í", "i") \
                .replace("ó", "o").replace("ú", "u")
    vowels = [c for c in plain if c in "aeiou"]
    return vowels[0] if len(vowels) == 1 else None


def normalize(text):
    # Normaliza un texto a una lista de palabras en minúsculas.
    return re.sub(r"[^\w\sáéíóúñü]", "", text.lower()).split()


def load_reference(category, sentence):
    # Busca el clip de referencia para una categoría y una frase.
    refs = pd.read_csv("referenzen.csv")
    hit = refs[(refs["ordner"] == f"clips/{category}") &
               (refs["sentence"].str.lower() == sentence.lower())]
    return hit.iloc[0] if not hit.empty else None


def target_values(category):
    # Valores de referencia: primero por palabra, si no por vocal.
    vok = pd.read_csv("referenz_vokale.csv")
    part = vok[vok["ordner"] == f"clips/{category}"]
    target_word = part.groupby("wort")[["f1", "f2"]].median()
    target_vowel = part.groupby("vokal")[["f1", "f2"]].median()
    return target_word, target_vowel


def vowel_tip(entry):
    # Consejo de pronunciación según la dirección de la desviación.
    # F1 alto = vocal más abierta, F2 bajo = vocal más retrasada.
    tips = []
    if entry["f1"] - entry["target_f1"] > 150:
        tips.append("suena demasiado abierta, abre menos la boca")
    elif entry["target_f1"] - entry["f1"] > 150:
        tips.append("suena demasiado cerrada, abre más la boca")
    if entry["f2"] - entry["target_f2"] > 300:
        tips.append("suena demasiado adelantada, relaja la lengua")
    elif entry["target_f2"] - entry["f2"] > 300:
        tips.append("suena demasiado retrasada, adelanta la lengua")
    return "; ".join(tips) if tips else "se desvía del sonido de referencia, repítela y compara"


def analyze(file_path, category, sentence):
    # Analiza una grabación y devuelve un diccionario con el resultado.
    reference = load_reference(category, sentence)
    if reference is None:
        raise SystemExit("No se encontró ningún clip de referencia para la categoría y la frase.")
    target_word, target_vowel = target_values(category)

    audio = load_16k(file_path)
    rec = KaldiRecognizer(get_model(), 16000)
    rec.SetWords(True)
    pcm = np.clip(audio * 32768, -32768, 32767).astype(np.int16).tobytes()
    rec.AcceptWaveform(pcm)
    recognized = json.loads(rec.FinalResult()).get("result", [])
    if not recognized:
        raise SystemExit("No se reconoció nada en la grabación.")

    # Techo de formantes según el género del hablante de referencia.
    ceiling = 5500 if "weiblich" in category else 5000
    sound = psm.Sound(audio, sampling_frequency=16000)
    formants = sound.to_formant_burg(
        time_step=0.01, max_number_of_formants=5, maximum_formant=ceiling
    )

    report = []
    for w in recognized:
        vowel = vowel_in_word(str(w["word"]))
        duration = w["end"] - w["start"]
        entry = {"word": w["word"], "start": round(w["start"], 2)}
        if vowel and duration >= 0.15:
            word_key = str(w["word"]).lower()
            if word_key in target_word.index:
                cell = target_word.loc[word_key]
            elif vowel in target_vowel.index:
                cell = target_vowel.loc[vowel]
            else:
                cell = None
            if cell is not None:
                # Se mide el tercio central de la palabra: el núcleo
                # estable de la vocal, sin las transiciones consonánticas.
                f1s, f2s = [], []
                for t in np.arange(w["start"] + duration/3, w["end"] - duration/3, 0.01):
                    f1 = formants.get_value_at_time(1, t)
                    f2 = formants.get_value_at_time(2, t)
                    if f1 is None or f2 is None:
                        continue
                    if 200 <= f1 <= 1000 and 700 <= f2 <= 3000:
                        f1s.append(f1); f2s.append(f2)
                if len(f1s) >= 3:
                    f1, f2 = float(np.median(f1s)), float(np.median(f2s))
                    s1, s2 = float(cell["f1"]), float(cell["f2"])
                    entry.update({
                        "vowel": vowel,
                        "f1": round(f1), "target_f1": round(s1),
                        "f2": round(f2), "target_f2": round(s2),
                        "flagged": abs(f1 - s1) > 150 or abs(f2 - s2) > 300,
                    })
        # Diagnóstico consonántico: rr, h muda inicial, s final.
        word_audio = audio[int(w["start"] * 16000):int(w["end"] * 16000)]
        cons = check_word(str(w["word"]), word_audio)
        if cons:
            entry["consonants"] = cons
        report.append(entry)

    # Comparación de la frase dicha con la frase esperada.
    spoken = [str(w["word"]) for w in recognized]
    matcher = SequenceMatcher(a=normalize(sentence), b=spoken)
    errors = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        errors.append((tag, " ".join(normalize(sentence)[i1:i2]),
                            " ".join(spoken[j1:j2])))

    return {"reference": reference, "spoken": spoken,
            "errors": errors, "report": report}


def print_report(result):
    # Imprime el informe completo en la consola.
    print("\nClip de referencia:", result["reference"]["path"])
    print("Reconocido:", " ".join(result["spoken"]))
    print("\nComparación de palabras:")
    if not result["errors"]:
        print("  Frase reproducida correctamente.")
    for tag, expected, heard in result["errors"]:
        if tag == "delete":
            print(f"  FALTA:      '{expected}' no se pronunció")
        elif tag == "insert":
            print(f"  DE MÁS:     '{heard}' se pronunció adicionalmente")
        else:
            print(f"  DIFERENTE:  esperado '{expected}', oído '{heard}'")

    print("\nVocales:")
    for e in result["report"]:
        if "vowel" in e:
            mark = "  <-- revisar" if e["flagged"] else ""
            print(f"  '{e['word']}' ({e['vowel']}): F1 {e['f1']}/ref {e['target_f1']}, "
                  f"F2 {e['f2']}/ref {e['target_f2']}{mark}")

    print("\nConsonantes:")
    hay_consonantes = False
    for e in result["report"]:
        cons = e.get("consonants")
        if not cons:
            continue
        hay_consonantes = True
        for tipo, d in cons.items():
            if tipo == "rr":
                if d["ok"]:
                    print(f"  '{e['word']}' (rr): {d['closures']} cierres, vibrante múltiple bien")
                else:
                    print(f"  '{e['word']}' (rr): {d['closures']} cierre(s), suena a vibrante simple")
            elif tipo == "h":
                if d["ok"]:
                    print(f"  '{e['word']}' (h): bien, sin soplo inicial")
                else:
                    print(f"  '{e['word']}' (h): empieza con soplo; la h del español es muda")
            elif tipo == "s":
                if d["ok"]:
                    print(f"  '{e['word']}' (s final): bien, la s final se oye")
                else:
                    print(f"  '{e['word']}' (s final): la s final apenas se oye")
    if not hay_consonantes:
        print("  (sin palabras con rr, h inicial o s final)")

    # Resumen: primero palabras, después vocales, como máximo dos consejos.
    missing = [s for tag, s, _ in result["errors"] if tag == "delete"]
    extra = [h for tag, _, h in result["errors"] if tag == "insert"]
    changed = [(s, h) for tag, s, h in result["errors"] if tag == "replace"]
    flagged = [e for e in result["report"] if e.get("flagged")]
    consonant_issues = []
    for e in result["report"]:
        for tipo, d in (e.get("consonants") or {}).items():
            if not d["ok"]:
                consonant_issues.append((e["word"], tipo))

    print("\nResumen:")
    if missing:
        print(f"  Puede que falten estas palabras: {', '.join(missing)}.")
    for s, h in changed:
        print(f"  '{h}' no suena como '{s}', trabájala.")
    if extra:
        print(f"  Se pronunció de más: {', '.join(extra)}, "
              "habla más despacio y con más claridad.")
    for e in flagged[:2]:
        print(f"  Vocal '{e['vowel']}' en '{e['word']}': {vowel_tip(e)}.")
    if len(flagged) > 2:
        print(f"  ({len(flagged) - 2} vocales más ligeramente desviadas, detalles arriba.)")
    for word, tipo in consonant_issues[:3]:
        if tipo == "rr":
            print(f"  '{word}': la rr suena a r simple, hazla vibrar varias veces.")
        elif tipo == "h":
            print(f"  '{word}': no pronuncies la h al principio, es muda en español.")
        else:
            print(f"  '{word}': pronuncia la s final con claridad.")

    if not (missing or changed or extra):
        if not flagged and not consonant_issues:
            print("  Muy bien, frase pronunciada con claridad.")
        else:
            print("  La frase está bien, solo hay que pulir los puntos marcados.")
