# consonantes.py
# Análisis de tres fenómenos consonánticos del español:
#   1. "rr" (vibrante múltiple) frente a "r" (vibrante simple)
#   2. "h" muda al principio de palabra
#   3. "s" al final de palabra
# Trabaja sobre audio mono de 16 kHz y los tiempos de palabra de Vosk.
# Usa solo la biblioteca estándar de Python (módulo math).

import math

SR = 16000

# ---------- clasificación ortográfica (sin audio) ----------

def has_double_r(word):
    # "rr" en la ortografía: carro, perro, terreno...
    return "rr" in word.lower()

def starts_with_mute_h(word):
    # h inicial seguida de vocal: hola, hacer, hoy...
    # "ch" no cuenta: ahí la h va seguida de consonante.
    w = word.lower()
    return len(w) >= 2 and w[0] == "h" and w[1] in "aeiouáéíóú"

def ends_with_s(word):
    # s final: más, los, tacos...
    w = word.lower()
    return len(w) >= 2 and w.endswith("s")

# ---------- señal ----------

def envelope_db(audio, frame=80):
    # Envolvente RMS en dB con tramas de 5 ms (80 muestras a 16 kHz).
    n = len(audio) // frame
    db = []
    for i in range(n):
        seg = audio[i * frame:(i + 1) * frame]
        acc = 0.0
        for x in seg:
            acc += float(x) * float(x)
        rms = math.sqrt(acc / len(seg) + 1e-12)
        db.append(20.0 * math.log10(rms + 1e-12))
    return db

def count_closures(audio):
    # Cuenta los cierres (tramos de baja energía) en el 60 % central de
    # la palabra. La vibrante simple tiene 1 cierre, la múltiple 2-4.
    n = len(audio)
    a, b = int(n * 0.2), int(n * 0.8)
    db = envelope_db(audio[a:b])
    if not db:
        return 0
    orden = sorted(db)
    peak = orden[int(len(orden) * 0.95)]      # percentil 95 aproximado
    threshold = peak - 12.0                   # cierre = 12 dB por debajo
    count = 0
    prev = False
    for d in db:
        below = d < threshold
        if below and not prev:
            count += 1
        prev = below
    return count

def onset_periodicity(audio, ms=60):
    # Periodicidad del inicio de la palabra (autocorrelación normalizada).
    # Un inicio vocalico es periódico (valor alto); una [h] sonora es
    # ruido aperiódico (valor bajo).
    n = min(len(audio), SR * ms // 1000)
    if n < 200:
        return 1.0
    seg = [float(x) for x in audio[:n]]
    m = sum(seg) / n
    seg = [x - m for x in seg]
    energy = sum(x * x for x in seg)
    if energy < 1e-8:
        return 0.0
    best = 0.0
    for lag in range(60, 400):                # f0 entre 40 y 260 Hz
        num = 0.0
        for i in range(n - lag):
            num += seg[i] * seg[i + lag]
        r = num / energy
        best = max(best, r)
    return best

def tail_zcr(audio, ms=120):
    # Tasa de cruces por cero al final de la palabra. Una [s] es ruido
    # de alta frecuencia (valor alto); una vocal o una pausa, no.
    n = min(len(audio), SR * ms // 1000)
    if n < 100 or len(audio) < 200:
        return 0.0
    seg = audio[len(audio) - n:]
    crossings = 0
    for i in range(1, len(seg)):
        a, b = float(seg[i - 1]), float(seg[i])
        if (a <= 0.0 < b) or (a >= 0.0 > b):
            crossings += 1
    return crossings / len(seg)

# ---------- diagnóstico por palabra ----------
# Umbrales provisionales. Se calibran con los hablantes nativos
# ejecutando referenzen_konsonanten.py.

TRILL_MIN_CLOSURES = 2
ONSET_MIN_PERIODICITY = 0.35
TAIL_MIN_ZCR = 0.12

def check_word(word, audio):
    # Diagnóstico consonántico de una palabra.
    # Devuelve None si la palabra no entra en ningún fenómeno,
    # si no, un dict con una clave por fenómeno.
    w = word.lower()
    out = {}
    if has_double_r(w):
        closures = count_closures(audio)
        out["rr"] = {"closures": closures,
                     "ok": closures >= TRILL_MIN_CLOSURES}
    if starts_with_mute_h(w):
        periodicity = onset_periodicity(audio)
        out["h"] = {"periodicity": round(periodicity, 2),
                    "ok": periodicity >= ONSET_MIN_PERIODICITY}
    if ends_with_s(w):
        zcr = tail_zcr(audio)
        out["s"] = {"zcr": round(zcr, 3),
                    "ok": zcr >= TAIL_MIN_ZCR}
    return out or None
