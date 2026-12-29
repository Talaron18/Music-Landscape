#!/usr/bin/env python3
"""What can a signal tell us about music?

    python main.py song.mp3              measures the song and prints the text for a language model
    python main.py song.mp3 --story      also asks a language model for the moving story (needs an API key, see README)
    python main.py song.mp3 --json out.json

Steps
  1 cut      split the song where loudness, notes, tone colour and the sound embedding change; name the parts, find parts that come back
  2 measure  15 signal axes for every part (beat, drums, brightness, echo ...), key, tempo, loudness range, sudden rise
  3 tag      type and instruments (Cnn14), exact style (MAEST), picture words, grandeur and singer (CLAP), melody height (Basic Pitch)
  4 mood     mood words for the song, and again for the music without the voice (Spleeter)
  5 write    one text with the whole song and its parts, for a language model
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, json, subprocess, sys, warnings
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import scipy.fft
import scipy.signal as ss
from scipy.ndimage import median_filter, uniform_filter1d

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def frames(x, frame_length, hop_length, axis=-1, **_):
    """Overlapping frames of the last axis as columns, without a copy."""
    n = 1 + (x.shape[-1] - frame_length) // hop_length
    return np.lib.stride_tricks.as_strided(x, x.shape[:-1] + (frame_length, n), x.strides[:-1] + (x.strides[-1], x.strides[-1] * hop_length),
                                           writeable=False)


if sys.maxsize < 2**32:     # inside a browser: librosa's own version asks for more than 32 bits can address
    import librosa.util.utils
    librosa.util.frame = librosa.util.utils.frame = frames

MODEL = Path(os.environ.get("PIPE_MODEL", HERE / "model"))
SR = 22050          # axes
SR_TAG = 32000      # sound tagger
SR_VOICE = 16000    # singer check
CLIP = 30           # seconds measured per part
MAX_SECONDS = 600
KEYS = ["C", "C sharp", "D", "E flat", "E", "F", "F sharp", "G", "A flat", "A", "B flat", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# order of the 13 measured axes in the learned file
ORDER = ["steady beat", "note starts", "drum hits", "sharp attacks", "short notes", "fullness", "loud-soft range",
         "brightness", "deep bass", "five-note fit", "major", "repetition", "melody movement"]
AXES = ["steady beat", "note starts per second", "drum hits", "sharp attacks", "short notes", "fullness",
        "loud-soft range", "brightness", "deep bass", "five-note scale fit", "major (minus = minor)", "repetition",
        "melody movement", "echo", "stereo width"]
GROUPS = [["voice"], ["synthesizer"], ["piano"], ["guitar", "ukulele", "mandolin", "banjo"],
          ["saxophone", "trumpet", "trombone", "flute", "clarinet"]]


# ---------------------------------------------------------------- input and learned numbers

@lru_cache(None)
def learned():
    z = np.load(MODEL / "learned.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def read(path, sr):
    """Decode any audio or video file to stereo samples, shape (n, 2)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe", "-t", str(MAX_SECONDS), "-i", str(path),
           "-map", "0:a:0", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    y = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)
    if len(y) < sr * 20:
        raise ValueError("Could not read at least 20 seconds of audio from this file.")
    return y


def apply_model(name, x):
    """Decision value of a frozen linear model or RBF support vector machine."""
    d = learned()
    x = (np.atleast_2d(x) - d[name + "mu"]) / d[name + "sd"]
    if name + "w" in d:
        return x @ d[name + "w"] + float(d[name + "b"])
    sv = d[name + "sv"]
    k = np.exp(-float(d[name + "g"]) * np.maximum((x**2).sum(1)[:, None] + (sv**2).sum(1) - 2 * x @ sv.T, 0))
    return k @ d[name + "a"] + float(d[name + "b"])


def percentile(name, value):
    return float(np.searchsorted(learned()[name + "ref"], value) / len(learned()[name + "ref"]))


# ---------------------------------------------------------------- sound tagger (PANNs Cnn14, run with ONNX)

@lru_cache(None)
def session():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("PIPE_THREADS", os.cpu_count() or 1))
    return ort.InferenceSession(str(MODEL / "cnn14_conv.onnx"), o, providers=["CPUExecutionProvider"])


HOP = 320           # 100 spectrum frames a second
CHUNK, EDGE = 1024, 128     # frames sent through the network at once, and the overlap that is thrown away on each side


def log_mel(y):
    """The tagger's input for a whole song: short-time Fourier transform, 64 mel bands, decibels."""
    w = (.5 - .5 * np.cos(2 * np.pi * np.arange(1024) / 1024)).astype(np.float32)
    z = frames(np.pad(y, 512, mode="reflect"), 1024, HOP).T
    return np.concatenate([10 * np.log10(np.maximum(np.abs(np.fft.rfft(z[i:i + 2000] * w, axis=1))**2 @ learned()["mel"], 1e-10))
                           for i in range(0, len(z), 2000)]).astype(np.float32)


def chunks(x):
    """Overlapping pieces of the spectrum: (piece, first output step to keep, last)."""
    step = CHUNK - 2 * EDGE
    x = np.pad(x, ((0, -len(x) % 32), (0, 0)), constant_values=-100)
    for i in range(0, max(1, len(x) - 2 * EDGE), step):
        c = x[i:i + CHUNK]
        yield c[None, None], 0 if i == 0 else EDGE // 32, None if i + CHUNK >= len(x) else (CHUNK - EDGE) // 32


def pooled(m, times):
    """Tags and embedding for a list of times in seconds; m holds one step of 0.32 s per row."""
    d = learned()
    k = np.clip((np.asarray(times) / .32).astype(int), 0, len(m) - 1)
    v = m[k]
    e = np.maximum((v.max(0) + v.mean(0)) @ d["fc1"].T.astype(np.float32) + d["fc1b"], 0)
    return 1 / (1 + np.exp(-(e @ d["fc2"].T.astype(np.float32) + d["fc2b"]))), e


# ---------------------------------------------------------------- exact style (MAEST, 519 Discogs styles, run with ONNX)

STYLE_FRAMES = 1876     # 30 s


@lru_cache(None)
def style_session():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("PIPE_THREADS", os.cpu_count() or 1))
    return ort.InferenceSession(str(MODEL / "styles.onnx"), o, providers=["CPUExecutionProvider"])


def style_inputs(y, count=2):
    """Two stretches of 30 s, one and two thirds into the song, as 96 mel bands with the scaling this model was trained with."""
    w = (.5 - .5 * np.cos(2 * np.pi * np.arange(512) / 512)).astype(np.float32)
    z = frames(np.pad(y, 256), 512, 256).T
    mel = librosa.filters.mel(sr=SR_VOICE, n_fft=512, n_mels=96, fmin=0, fmax=8000).T
    if len(z) < STYLE_FRAMES:
        z = np.tile(z, (STYLE_FRAMES // len(z) + 1, 1))
    last = len(z) - STYLE_FRAMES
    for a in sorted({int(last * (i + 1) / (count + 1)) for i in range(count)}):
        x = np.log10(1 + 1e4 * (np.abs(np.fft.rfft(z[a:a + STYLE_FRAMES] * w, axis=1))**2 @ mel))
        yield ((x - 2.06755686098554) / (2 * 1.268292820667291))[None].astype(np.float32)


def styles(p, most=6, least=.08):
    """The clearest styles with their confidence, or an empty list if the model could not run."""
    if p is None:
        return []
    best = {}
    for name, v in zip(json.loads((MODEL / "styles.json").read_text(encoding="utf8")), p):
        name = name.split("---")[1]     # the same style can stand under two families, such as Disco
        best[name] = max(best.get(name, 0), float(v))
    o = sorted(best.items(), key=lambda q: -q[1])[:most]
    return [(a, round(v, 2)) for i, (a, v) in enumerate(o) if v >= least or i < 2]


# ---------------------------------------------------------------- picture words (CLAP: compares sound with words, run with ONNX)

SR_PICTURE = 44100


@lru_cache(None)
def picture_session():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("PIPE_THREADS", os.cpu_count() or 1))
    return ort.InferenceSession(str(MODEL / "pictures.onnx"), o, providers=["CPUExecutionProvider"])


def picture_inputs(y, parts):
    """Up to three stretches of 7 s from every part, as 64 mel bands: (number of the part, spectrum)."""
    size = 7 * SR_PICTURE
    w = (.5 - .5 * np.cos(2 * np.pi * np.arange(1024) / 1024)).astype(np.float32)
    for i, p in enumerate(parts):
        a, d = p["start"], p["end"] - p["start"]
        n = int(np.clip(round(d / 15), 1, 3))
        for k in range(n):
            t = a + max(0, d - 7) * (k + 1) / (n + 1)
            x = y[int(t * SR_PICTURE):int((t + min(d, 7)) * SR_PICTURE)]
            z = frames(np.pad(np.resize(x, size), 512, mode="reflect"), 1024, 320).T
            yield i, (10 * np.log10(np.maximum(np.abs(np.fft.rfft(z * w, axis=1))**2 @ learned()["pic_mel"], 1e-10)))[None, None].astype(np.float32)


def picture_words(e, least=1.1, most=6, plain=False):
    """The words that fit the sound clearly better than usual, compared with other words of the same kind.
    plain: an instrumental piece without drums; a word must then also stand out among other pieces of that sort."""
    d = learned()
    fit = d["pic_text"].astype(np.float32) @ (e / np.linalg.norm(e))
    z = (fit - d["pic_mu"]) / d["pic_sd"]
    y = (fit - d["pic_mu_plain"]) / d["pic_sd_plain"] if plain else z.copy()
    kind = np.array([str(k) for k in d["pic_kind"]])
    for k in set(kind):
        z[kind == k] -= z[kind == k].mean()
        y[kind == k] -= y[kind == k].mean()
    z = np.minimum(z, y)
    least = .8 if plain else least
    out, used = [], {}
    for i in np.argsort(-z):
        if z[i] < least or len(out) == most:
            break
        if used.get(kind[i], 0) < 2:
            used[kind[i]] = used.get(kind[i], 0) + 1
            out.append((str(d["pic_words"][i]), round(float(z[i]), 1)))
    return out


# ---------------------------------------------------------------- the music without the voice (the voice model of Spleeter, Deezer, MIT)

VOICE_N, VOICE_HOP = 4096, 1024


@lru_cache(None)
def voice_session():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("PIPE_THREADS", os.cpu_count() or 1))
    return ort.InferenceSession(str(MODEL / "voice.onnx"), o, providers=["CPUExecutionProvider"])


def voice_window():
    return (.5 - .5 * np.cos(2 * np.pi * np.arange(VOICE_N) / VOICE_N)).astype(np.float32)


def voice_inputs(y, parts):
    """The same stretches as in picture_inputs, one behind the other: their numbers, their spectra and the pieces for the voice model."""
    of, z = [], []
    for i, p in enumerate(parts):
        a, d = p["start"], p["end"] - p["start"]
        n = int(np.clip(round(d / 15), 1, 3))
        for k in range(n):
            t = a + max(0, d - 7) * (k + 1) / (n + 1)
            x = np.resize(y[int(t * SR_PICTURE):int((t + min(d, 7)) * SR_PICTURE)], 7 * SR_PICTURE)
            q = frames(np.pad(x, (VOICE_N // 2, VOICE_N)), VOICE_N, VOICE_HOP).T
            of.append(i)
            z.append(np.fft.rfft(q * voice_window(), axis=1).astype(np.complex64))
    gain = 10**(-15 / 20) / (np.sqrt(np.mean(y**2)) + 1e-9)         # the model expects the level of a finished record
    m = np.abs(np.concatenate(z))[:, :1024].astype(np.float32) * gain
    m = np.pad(m, ((0, -len(m) % 512), (0, 0))).reshape(-1, 1, 1, 512, 1024)
    return of, z, gain, list(m)


def without_voice(z, gain, found):
    """The stretches again without the voice, and the share of the energy that is left in each."""
    v = np.concatenate([np.asarray(f).reshape(-1, 1024) for f in found])
    w, at, out, left = voice_window(), 0, [], []
    for q in z:
        m = np.abs(q[:, :1024]) * gain
        b = v[at:at + len(q)]
        at += len(q)
        a = np.maximum(m - b, 0)
        k = np.ones(q.shape, np.float32)
        k[:, :1024] = (a**2 + 1e-10) / (a**2 + b**2 + 2e-10)
        left.append(float(np.sum(np.abs(q * k)**2) / (np.sum(np.abs(q)**2) + 1e-12)))
        f = np.fft.irfft(q * k, axis=1).astype(np.float32) * w
        y, n = np.zeros((2, VOICE_HOP * len(f) + VOICE_N), np.float32)
        for i, r in enumerate(f):
            y[i * VOICE_HOP:i * VOICE_HOP + VOICE_N] += r
            n[i * VOICE_HOP:i * VOICE_HOP + VOICE_N] += w * w
        out.append((y / np.maximum(n, 1e-3))[VOICE_N // 2:VOICE_N // 2 + 7 * SR_PICTURE])
    g = 10**(-15 / 20) / (np.sqrt(np.mean(np.square(out))) + 1e-9)
    return [o * g for o in out], left


def bare_words(e):
    """Mood words for music whose voice was taken out, compared with songs treated in the same way."""
    d = learned()
    v = d["mood_w"][:-2] @ (e / np.linalg.norm(e)) + d["mood_b"][:-2]
    return {str(k): float(np.searchsorted(r, x) / len(r)) for k, r, x in zip(d["words"], d["bare_ref"], v)}


# ---------------------------------------------------------------- melody height (Basic Pitch, a small model that finds notes, run with ONNX)

NOTE_SIZE = 43844       # 2 s
NOTE_NAMES = "C C# D D# E F F# G G# A A# B".split()


@lru_cache(None)
def note_session():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("PIPE_THREADS", os.cpu_count() or 1))
    return ort.InferenceSession(str(MODEL / "notes.onnx"), o, providers=["CPUExecutionProvider"])


def note_inputs(y, parts):
    """Up to six stretches of 2 s from every part: (number of the part, samples)."""
    for i, p in enumerate(parts):
        a, d = p["start"], p["end"] - p["start"]
        n = int(np.clip(round(d / 4), 1, 6))
        for k in range(n):
            t = int((a + (d - 2) * (k + .5) / n) * SR)
            x = y[max(t, 0):max(t, 0) + NOTE_SIZE]
            if len(x) == NOTE_SIZE:
                yield i, x[None, :, None].astype(np.float32)


def melody_height(found):
    """The middle pitch of the top line as a MIDI number, or None if too few notes are clear."""
    x = np.concatenate([np.asarray(f).reshape(-1, 88) for f in found])
    p = np.arange(88) + 21
    x = np.where((p >= 50) & (x > .3), x * np.exp((p - 60) / 12), 0)
    clear = x.max(1) > 0
    return float(np.median(x.argmax(1)[clear]) + 21) if clear.mean() > .15 else None


NOTE_HOP = NOTE_SIZE - 30 * 256       # stretches overlap by 30 frames, and 15 frames are cut from both ends
HIGH = 79               # G5


def high_inputs(y, parts, use):
    """The first 24 s of every part without singing, in overlapping stretches of 2 s: (number of the part, samples)."""
    y = y / (np.abs(y).max() + 1e-9) * .8
    for i, p in enumerate(parts):
        a, b = int(max(p["start"], 0) * SR), int(min(p["end"], p["start"] + 24) * SR)
        if use[i] and b - a >= 6 * SR:
            x = np.pad(y[a:b], (15 * 256, NOTE_SIZE))
            for k in range(0, b - a, NOTE_HOP):
                yield i, x[k:k + NOTE_SIZE][None, :, None].astype(np.float32)


def high_pattern(found, length):
    """How the high notes (G5 and above) are arranged. Checked on piano clips with known notes: two at a time, the same note and silence are
    right in more than 90% of the cases, "even" is not sure enough for a word and is given as a number."""
    z = np.concatenate([np.asarray(f).reshape(-1, 88)[15:-15] for f in found])[:int(length * SR / 256)]
    mid = z[1:-1]
    at, note = np.nonzero((mid > .6) & (mid >= z[:-2]) & (mid > z[2:]))
    groups = []         # notes that start within 50 ms belong together
    for k, n in zip(at, note):
        t = (k + 1) * 256 / SR
        if groups and t - groups[-1][0] < .05:
            groups[-1][1][n + 21] = max(groups[-1][1].get(n + 21, 0), mid[k, n])
        else:
            groups.append((t, {n + 21: mid[k, n]}))
    line = []
    for t, g in groups:
        top = max(g)
        if top >= HIGH:
            line.append((t, top, any(HIGH <= n and 0 < top - n < 12 and v >= .6 * g[top] for n, v in g.items())))
    if len(line) < max(6, .75 * length):
        return None
    gaps = np.diff([q[0] for q in line])
    step = float(np.median(gaps))
    quiet = np.diff(np.r_[0, [t for t, _ in groups], length])
    return dict(step=round(step, 2), even=round(float(np.mean(abs(gaps - step) <= .2 * step)), 2), double=round(float(np.mean([q[2] for q in line])), 2),
                same=round(float(np.mean([a[1] == b[1] for a, b in zip(line, line[1:])])), 2), silence=round(float(quiet[quiet >= .8].sum() / length), 2),
                rate=round(len(line) / length, 2), height=float(np.median([q[1] for q in line])))


def high_words(h):
    if not h:
        return ""
    o = (["two at a time"] if h["double"] >= .5 else ["one at a time"] if h["double"] <= .15 else []) + (["mostly the same note again"] if h["same"] >= .4 else [])
    if h["silence"] >= .3:
        o.append("in small groups with silence between them")
    elif h["rate"] >= 2 and h["silence"] == 0:
        o.append(f"{'a very fast, ' if h['step'] <= .15 else 'an '}unbroken row without silence, about one every {h['step']:.2f} s, {100 * h['even']:.0f}% of the steps equally long")
    elif h["double"] < .5 and h["same"] < .4:
        return ""
    return f"; high notes around {note_name(h['height'])}: " + ", ".join(o)


def note_name(m):
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def grandeur(e):
    """How grand the sound is: a score learned from songs that critics called epic, majestic, sprawling or powerful."""
    d = learned()
    return float(d["grand_w"] @ (e / np.linalg.norm(e)) + d["grand_b"])


def east_asian(found):
    """Mean surety (0 to 1) that this is a traditional East Asian recording. It misses modern productions and cannot tell the countries apart."""
    d = learned()
    return float(np.mean([1 / (1 + np.exp(-(d["east_w"] @ (e / np.linalg.norm(e)) + d["east_b"]))) for e in found]))


# ---------------------------------------------------------------- key of the whole song, and parts that come back

def note_map(y):
    """Energy of every semitone from A1 over six octaves, about 11 times a second, corrected if the song is tuned high or low."""
    w = np.hanning(8193)[:-1].astype(np.float32)
    z = frames(np.pad(y, 4096), 8192, 2048).T
    fr = np.fft.rfftfreq(8192, 1 / SR)
    b = 36 * np.log2(np.maximum(fr, 1) / 55)
    grid = np.arange(216)
    m = np.maximum(0, 1 - np.abs(b[None] - grid[:, None])) * (fr > 30)
    near = np.abs(b[None] - grid[:, None]).argmin(1)
    for q in range(216):
        if m[q].sum() < .5:
            m[q] = 0
            m[q, near[q]] = 1
    m = (m / m.sum(1, keepdims=True)).T.astype(np.float32)
    q = np.concatenate([np.abs(np.fft.rfft(z[i:i + 500] * w, axis=1)).astype(np.float32) @ m for i in range(0, len(z), 500)]).T
    q = np.roll(q, [0, -1, 1][int(np.argmax([q[j::3].sum() for j in range(3)]))], 0)
    return np.array([q[max(0, 3 * j - 1):3 * j + 2].sum(0) for j in range(72)])


# Albrecht and Shanahan 2013: how often each note is used in major and minor pieces
KEY_MAJOR = [.238, .006, .111, .006, .137, .094, .016, .214, .009, .080, .008, .081]
KEY_MINOR = [.220, .006, .104, .123, .019, .103, .012, .214, .062, .022, .061, .052]


def song_key(q):
    k = q[12:60]
    m = np.log1p(100 * k / (k.max(0, keepdims=True) + 1e-9)).mean(1)
    c = np.roll(m.reshape(4, 12).sum(0), 9)         # the lowest row is an A
    return max((np.corrcoef(np.roll(p, i), c)[0, 1], KEYS[i] + " " + n)
               for p, n in ((KEY_MAJOR, "major"), (KEY_MINOR, "minor")) for i in range(12))[1]


def shifted(a, b, need):
    """Mean similarity of two stretches for every time shift: a correlation, calculated with the FFT."""
    n = len(a) + len(b)
    r = np.fft.irfft((np.conj(np.fft.rfft(a, n, axis=0)) * np.fft.rfft(b, n, axis=0)).sum(1), n)
    g = np.arange(1 - len(a), len(b))
    size = np.minimum(len(a), len(b) - g) - np.maximum(0, -g)
    return (r[g] / np.maximum(size, 1))[size >= need], g[size >= need]


# weights learned from the section labels of 50 RWC pop songs (AIST annotation); "least" is the surety needed for a mark
RETURNS = dict(least=.6, bias=-3.618, mean=np.array([0.2708, 0.2761, 0.3032, 0.3013, 0.5317, 0.1924, -4.645, 0.2025, 0.7281]),
               sd=np.array([0.3079, 0.1991, 0.3608, 0.2133, 0.2458, 0.3562, 5.041, 0.3523, 0.1951]), weight=np.array([0.1778, 1.169, 0.06025, -0.5313, 0.4202, 0.5432, 0.9522, 0.4341, 0.3938]))


def find_returns(q, y, parts):
    """For every part: the number of the earlier part that it repeats, or None."""
    k = q[3:69]
    k = np.log1p(100 * k / (np.percentile(k.max(0), 95) + 1e-9))
    n = int(k.shape[1] * 2048 / SR * 2)             # two steps a second
    means = lambda m: np.array([m[:, a:max(b, a + 1)].mean(1) for a, b in zip(*(lambda e: (e, e[1:]))(np.linspace(0, m.shape[1], n + 1).astype(int)))])
    unit = lambda x: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    p = np.abs(librosa.stft(y, n_fft=2048, hop_length=2048))**2
    tone = means(10 * np.log10(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=64, fmin=40, fmax=10000) @ p + 1e-5))
    k, loud = means(k), tone.mean(1)
    c = sum(k[:, i:i + 12] for i in range(0, 60, 12)) + np.pad(k[:, 60:], ((0, 0), (0, 6)))
    f = [unit(k - k.mean(0)), unit(c - c.mean(0)), unit(c - c.mean(1, keepdims=True)), unit(tone - tone.mean(0))]
    at = [(int(x["start"] * 2), min(max(int(x["end"] * 2), int(x["start"] * 2) + 6), n)) for x in parts]
    out = [None] * len(parts)
    for j, (j0, j1) in enumerate(at):
        best = RETURNS["least"]
        for i, (i0, i1) in enumerate(at[:j]):
            if i1 - i0 < .5 * (j1 - j0) or j1 - j0 < 10:
                continue
            s = [shifted(x[i0:i1], x[j0:j1], max(10, int(.5 * (j1 - j0)))) for x in f]
            if not len(s[0][1]):
                continue
            z = int((s[0][0] + .5 * s[1][0]).argmax())
            g = int(s[0][1][z])
            t = np.arange(max(0, -g), min(i1 - i0, j1 - j0 - g))
            a, b = loud[i0 + t], loud[j0 + t + g]
            x = np.array([s[0][0][z], s[0][0].max() - np.median(s[0][0]), s[1][0][z], s[1][0][z] - np.median(s[1][0]), s[2][0][z], s[3][0][z],
                          -abs(a.mean() - b.mean()), np.corrcoef(a, b)[0, 1] if len(t) > 5 and a.std() * b.std() > 0 else 0, len(t) / (j1 - j0)])
            v = 1 / (1 + np.exp(-(((x - RETURNS["mean"]) / RETURNS["sd"]) @ RETURNS["weight"] + RETURNS["bias"])))
            if v > best:
                best, out[j] = v, i
    return out


# ---------------------------------------------------------------- loudness as people hear it (ITU-R BS.1770)

def hearing_filter(sr):
    """Two second-order IIR sections: a high shelf for the head and a high pass, made from analogue filters with the bilinear transform."""
    k, q, h = np.tan(np.pi * 1681.974450955533 / sr), .7071752369554196, 10**(3.999843853973347 / 20)
    b, a0 = h**.4996667741545416, 1 + k / q + k * k
    shelf = [(h + b * k / q + k * k) / a0, 2 * (k * k - h) / a0, (h - b * k / q + k * k) / a0, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    k, q = np.tan(np.pi * 38.13547087602444 / sr), .5003270373238773
    a0 = 1 + k / q + k * k
    return np.array([shelf, [1, -2, 1, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]])


def loudness_range(stereo, sr):
    """Difference between the loud and the soft passages in LU (EBU Tech 3342)."""
    p = (ss.sosfilt(hearing_filter(sr), stereo, axis=0)**2).sum(1)
    c, n = np.r_[0, np.cumsum(p, dtype=float)], 3 * sr
    a = np.arange(0, max(1, len(p) - n + 1), sr // 10)
    s = -.691 + 10 * np.log10((c[np.minimum(a + n, len(p))] - c[a]) / n + 1e-12)
    s = s[s > -70]
    s = s[s > 10 * np.log10(np.mean(10**(s / 10))) - 20]
    return float(np.percentile(s, 95) - np.percentile(s, 10))


TARGET = -13.5       # LUFS


def lu(p):
    return -.691 + 10 * np.log10(p + 1e-12)


def volume_curve(stereo, sr):
    """Power as the ear weighs it, ten values a second."""
    p = (ss.sosfilt(hearing_filter(sr), stereo, axis=0)**2).sum(1)
    n = sr // 10
    return p[:len(p) // n * n].reshape(-1, n).mean(1)


def integrated(p):
    """Loudness of a stretch (ITU-R BS.1770): blocks of 0.4 s, silence and very soft blocks left out."""
    c = np.r_[0, np.cumsum(p, dtype=float)]
    b = np.maximum(c[4:] - c[:-4], 0) / 4 if len(p) > 4 else p
    on = lu(b) > -70
    if not on.any():
        return -70.
    on &= lu(b) > lu(b[on].mean()) - 10
    return float(lu(b[on].mean()))


def part_volume(p, whole, start, end):
    """Loudness of a part against the whole song, change from its first to its last third, and the step at its start (4 s after against 4 s before)."""
    a, b = int(start * 10), min(int(end * 10), len(p))
    x = p[a:b]
    if len(x) < 20:
        return dict(level=0., change=0., step=0.)
    k, n = len(x) // 3, min(40, len(x))
    return dict(level=integrated(x) - whole, change=float(lu(x[-k:].mean()) - lu(x[:k].mean())),
                step=float(lu(x[:n].mean()) - lu(p[a - n:a].mean())) if a >= n else 0.)


def unevenness(p):
    """How much the loudness changes in the body of the song: LU between quiet and loud stretches of 8 s, without the first 10 s and the last 15 s."""
    on = np.flatnonzero(lu(p) > integrated(p) - 25)
    p = np.asarray(p[on[0]:on[-1] + 1], float) if len(on) else np.asarray(p, float)
    if len(p) < 160:
        return 99.
    a, b = min(100, len(p) // 8), len(p) - min(150, len(p) // 8)
    c = np.r_[0, np.cumsum(p)]
    t = np.arange(a, max(a + 1, b - 80))
    v = lu((c[t + 80] - c[t]) / 80)
    return float(np.percentile(v, 95) - np.percentile(v, 5))


def outbreak(stereo, sr, down=False):
    """The largest sudden rise in loudness that ends near the loudest place of the song: 8 s after against 8 s before. Returns LU and seconds.
    down: the largest sudden fall that starts near the loudest place."""
    n, k = int(.4 * sr), 20
    p = (ss.sosfilt(hearing_filter(sr), stereo, axis=0)**2).sum(1)
    p = p[:len(p) // n * n].reshape(-1, n).mean(1)
    if len(p) < 125:
        return 0., 0.
    db = lambda v: 10 * np.log10(v + 1e-9)
    c = np.r_[0, np.cumsum(p, dtype=float)]
    t = np.arange(k, len(p) - k)
    after, before = db((c[t + k] - c[t]) / k), db((c[t] - c[t - k]) / k)
    on = np.flatnonzero(db(p) > db(np.percentile(p, 95)) - 35) * .4
    if down:
        after, before = before, after
    ok = (t * .4 > on[0] + 15) & (t * .4 < on[-1] - 15) & (after > after.max() - 4)
    if not ok.any():
        return 0., 0.
    i = int(np.argmax(np.where(ok, after - before, -99)))
    return float(after[i] - before[i]), float(t[i] * .4)


# ---------------------------------------------------------------- step 1: cut the song and name the parts

def norm(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


LONG = 75            # seconds


def cut(stereo22, stereo32, m, penalty=.03, shortest=9):
    y = stereo32.mean(1)
    r = np.sqrt(np.convolve(y**2, np.ones(3200) / 3200, "same")[::1600])
    db = 20 * np.log10(r / np.percentile(r, 99) + 1e-5)
    on = np.flatnonzero(db > -40)
    t0, t1 = on[0] * .05, min(len(y) / SR_TAG, on[-1] * .05 + .3)
    y = y[int(t0 * SR_TAG):int(t1 * SR_TAG)]
    n = int(len(y) / SR_TAG)
    # sound embedding, 5 s windows every 2 s
    emb = [pooled(m, t0 + np.clip(np.arange(i - 2 + .16, i + 3, .32), 0, n - .01))[1] for i in range(0, n, 2)]
    emb = np.repeat(np.array(emb), 2, 0)[:n]
    # loudness, tone colour, notes and new sounds, one value per second
    z = stereo22.mean(1)[int(t0 * SR):int(t1 * SR)]
    p = np.abs(librosa.stft(z, n_fft=2048, hop_length=512))**2
    lm = 10 * np.log10(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=64, fmin=40, fmax=10000) @ p + 1e-6)
    ch = librosa.filters.chroma(sr=SR, n_fft=4096) @ np.abs(librosa.stft(z, n_fft=4096, hop_length=512))
    fr = SR / 512
    sec = lambda m: np.array([m[:, int(i * fr):max(int((i + 1) * fr), int(i * fr) + 1)].mean(1) for i in range(n)])
    loud = 10 * np.log10(sec(p.sum(0, keepdims=True))[:, 0] + 1e-9)
    flux = sec(np.maximum(np.diff(lm, axis=1), 0).mean(0, keepdims=True))[:, 0]
    notes = sec(ch)
    notes /= notes.max(1, keepdims=True) + 1e-9
    tone = sec(lm)
    ps = sec(p)
    bright = (ps * np.fft.rfftfreq(2048, 1 / SR)).sum(1) / (ps.sum(1) + 1e-9)
    full = (tone > tone.max() - 45).mean(1)
    clipped = np.clip(loud, loud.max() - 40, None)
    u, s, _ = np.linalg.svd(emb - emb.mean(0), full_matrices=False)
    groups = [(u[:, :8] * s[:8], 1), (norm(tone - tone.mean(1, keepdims=True)), .6), (clipped[:, None], .8),
              (notes - notes.mean(0), .5), (flux[:, None], .5)]
    f = np.concatenate([g / np.sqrt(g.var(0).sum() + 1e-9) * np.sqrt(w) for g, w in groups], 1)
    f = np.stack([f[np.clip(np.arange(n) + k, 0, n - 1)] for k in range(-2, 3)]).mean(0)
    # best cuts by dynamic programming: little change inside a part, a price for every cut
    cs = np.r_[np.zeros((1, f.shape[1])), np.cumsum(f, 0)]
    sq = np.r_[0, np.cumsum((f**2).sum(1))]
    lam = penalty * (sq[-1] - (cs[-1]**2).sum() / n)
    # nobody hears two minutes as one part: beyond LONG seconds a part gets dearer, up to the price of one cut after another LONG
    cost = lambda i, j: sq[j] - sq[i] - ((cs[j] - cs[i])**2).sum() / (j - i) + lam * max(0, j - i - LONG) / LONG
    best = np.full(n + 1, np.inf)
    best[0] = -lam
    back = np.zeros(n + 1, int)
    for j in range(shortest, n + 1):
        for i in [0] + list(range(shortest, j - shortest + 1)):
            c = best[i] + cost(i, j) + lam
            if c < best[j]:
                best[j], back[j] = c, i
    b = [n]
    while b[-1] > 0:
        b.append(int(back[b[-1]]))
    b = b[::-1]
    # move every cut to the sharpest change within 2.5 s
    hop = int(.1 * fr) + 1
    t_ = lm[:, ::hop]
    q = lm.shape[1] / t_.shape[1] / fr
    k = int(1 / q)
    nov = np.array([0 if i < k or i + k > t_.shape[1] else np.linalg.norm(t_[:, i:i + k].mean(1) - t_[:, i - k:i].mean(1))
                    for i in range(t_.shape[1])])
    edges = [0.]
    for x in b[1:-1]:
        lo, hi = int((x - 2.5) / q), int((x + 2.5) / q)
        edges.append((lo + int(nov[lo:hi].argmax())) * q)
    edges.append(float(n))
    en = (norm(clipped) + norm(flux) * .6 + norm(full) * .6 + norm(bright) * .3) / 2.5
    en = np.convolve(np.pad(en, 2, mode="edge"), np.ones(5) / 5, "valid")
    parts = []
    for i, j in zip(edges, edges[1:]):
        w = np.arange(int(i), max(int(j), int(i) + 2))
        w = w[w < n]
        slope = float(np.polyfit(np.arange(len(w)), en[w], 1)[0] * len(w)) if len(w) > 1 else 0.
        quiet = float(db[int((i + t0) / .05):int((j + t0) / .05) + 1].min())
        parts.append(dict(start=round(i + t0, 1), end=round(j + t0, 1), energy=round(float(en[w].mean()), 2), slope=slope, quietest=quiet))
    name_parts(parts)
    curve = [round(float(v), 2) for v in en]
    return parts, dict(t0=float(t0), t1=float(t1), curve=curve)


def name_parts(parts):
    """Opening, rise, climax, transition, falling back or ending, from the energy of each part."""
    e = np.array([p["energy"] for p in parts])
    m, top = len(parts), int(e.argmax())
    for i, p in enumerate(parts):
        peak = (i == 0 or e[i] >= e[i - 1]) and (i == m - 1 or e[i] >= e[i + 1])
        if i == top or (peak and i > 0 and e[i] > .6 * e.max() and e[i] > .25):
            p["role"] = "climax"
        elif i == 0:
            p["role"] = "opening"
        elif i == m - 1:
            p["role"] = "ending"
        elif e[i + 1] > e[i] >= e[i - 1]:
            p["role"] = "rise"
        elif e[i] < e[i - 1] and e[i + 1] > e[i]:
            p["role"] = "transition"
        elif e[i] > e[i - 1]:
            p["role"] = "rise"
        else:
            p["role"] = "falling back"
    c = [p for p in parts if p["role"] == "climax"]
    if len(c) > 1:
        for k, p in enumerate(c):
            p["role"] = f"climax {k + 1}"


def correct_names(parts, whole):
    """The first names follow energy only. Here loudness and tension correct them, because softer does not mean calmer."""
    if whole["even"]:
        for p in parts[1:-1]:
            p["role"] = "even"
        if len(parts) > 1:
            parts[0]["role"], parts[-1]["role"] = "opening", "ending"
        return
    top = None
    for i, p in enumerate(parts):
        if p["role"].startswith("climax"):
            top = p
        elif p["role"] == "rise" and p["volume"]["step"] <= -4:
            p["role"] = "transition"
        elif p["role"] == "falling back":
            if top is None:
                p["role"] = "transition"
            elif p["feel"] and p["feel"]["tense"] >= max(.6, top["feel"]["tense"]) and parts[i - 1]["role"].startswith("climax"):
                p["role"] = "climax goes on"

# ---------------------------------------------------------------- step 2: signal axes for one 30 s clip

def scaled(y):
    return y / (np.sqrt(np.mean(y**2)) + 1e-9) * .1


def signal_axes(y):
    y = scaled(y)
    a = {}
    s = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    fr = SR / 512
    f = librosa.fft_frequencies(sr=SR, n_fft=2048)
    e = s**2
    db = 10 * np.log10(e.sum(0) + 1e-9)
    on = db > np.percentile(db, 95) - 35
    e2, s2 = e[:, on], s[:, on]
    h, p = librosa.decompose.hpss(s2)
    m = librosa.power_to_db(librosa.feature.melspectrogram(S=e2, sr=SR, n_mels=48, fmin=60, fmax=9000), top_db=None)
    a["drum hits"] = float((p**2).sum() / ((h**2).sum() + (p**2).sum()))
    a["fullness"] = float((m > m.max(0) - 30).mean())
    a["brightness"] = float(np.median(np.log2((f[1:, None] * s2[1:]).sum(0) / (s2[1:].sum(0) + 1e-9))))
    a["deep bass"] = float(np.log10(e2[(f > 30) & (f < 150)].sum() / e2.sum() + 1e-4))
    a["loud-soft range"] = float(np.percentile(db, 95) - np.percentile(db, 20))
    o = librosa.onset.onset_strength(S=librosa.power_to_db(librosa.feature.melspectrogram(S=e, sr=SR, n_mels=64)), sr=SR)
    n = int(20 * fr)
    beat = []
    for i in range(0, len(o) - n + 1, n):
        z = o[i:i + n] - o[i:i + n].mean()
        c = np.correlate(z, z, "full")[n - 1:] / ((z**2).sum() + 1e-9)
        beat.append(c[int(fr * .25):int(fr * 2)].max())
    a["steady beat"] = float(np.mean(beat)) if beat else 0.
    a["note starts"] = float(len(librosa.onset.onset_detect(onset_envelope=o, sr=SR)) / (len(y) / SR))
    raw = librosa.feature.chroma_cqt(y=y, sr=SR)
    c = raw / (raw.sum(0) + 1e-9)
    q = c[:, on[:c.shape[1]]].mean(1)
    q = np.maximum(q - np.sort(q)[:2].mean(), 0)
    q /= q.sum() + 1e-9
    a["five-note fit"] = float(max(sum(q[(t + i) % 12] for i in (0, 2, 4, 7, 9)) for t in range(12)))
    # repetition: how well each 4 s matches the best other 4 s
    k = int(fr)
    m_ = min(c.shape[1], s.shape[1]) // k
    mf = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=e, sr=SR, n_mels=48)), n_mfcc=13)[1:]
    zr = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    v = np.array([c[:, i * k:(i + 1) * k].mean(1) for i in range(m_)]).T
    u = np.array([mf[:, i * k:(i + 1) * k].mean(1) for i in range(m_)]).T
    x = np.r_[zr(v), zr(u)] / 12**.5
    w = np.array([x[:, i:i + 4].ravel() for i in range(m_ - 4)])
    w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-9
    g = w @ w.T
    i = np.arange(len(g))
    g[abs(i[:, None] - i) < 8] = -1
    a["repetition"] = float(g.max(1).mean())
    # attacks and note length from a finer time grid
    s = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2
    fr2 = SR / 256
    mel = librosa.feature.melspectrogram(S=s, sr=SR, n_mels=40, fmin=80, fmax=9000)
    ref = np.percentile(mel.sum(0), 95)
    d_ = 10 * np.log10(mel / ref + 1e-6)
    d = (d_[:, 4:] - d_[:, :-4]) / (4 / fr2)
    a["sharp attacks"] = float(np.log(np.percentile(np.clip(d, 0, None).mean(0), 97) + 1))
    a["short notes"] = float(np.log(np.median(-d[(d < 0) & (d_[:, 4:] > -45)]) + 1))
    c = raw / (np.linalg.norm(raw, axis=0) + 1e-9)
    c = c.mean(1)
    fit = lambda t: max(np.corrcoef(np.roll(t, j), c)[0, 1] for j in range(12))
    a["major"] = float(fit(MAJOR) - fit(MINOR))
    return a


def melody_movement(y):
    """How often the strongest note changes to another note that lasts, per second."""
    k = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=512).argmax(0)
    n, run, last = 0, 1, -1
    for i in range(1, len(k)):
        run = run + 1 if k[i] == k[i - 1] else 1
        if run == 5 and k[i] != last:
            n += 1
            last = k[i]
    return n / (len(y) / SR)


def echo(m):
    """Log decay time of falling sounds in four bands."""
    w = ss.get_window("hann", 1024)
    p = np.abs(np.fft.rfft(frames(m, 1024, 128) * (w / w.sum())[:, None], axis=0))**2
    f = np.fft.rfftfreq(1024, 1 / SR)
    fr = SR / 128
    out = []
    for a, b in ((400, 800), (800, 1600), (1600, 3200), (3200, 6400)):
        e = uniform_filter1d(10 * np.log10(p[(f >= a) & (f < b)].sum(0) + 1e-12), 5)
        e = np.maximum(e, np.percentile(e, 98) - 55)
        i = np.flatnonzero(np.diff(np.r_[0, (np.diff(e) < -.02).astype(int), 0]))
        r = [(e[s] - e[t]) / (t - s) * fr for s, t in zip(i[::2], i[1::2]) if t - s >= 14 and e[s] - e[t] >= 6]
        if len(r) >= 5:
            out.append(np.log(60 / np.percentile(r, 85)))
    return float(np.mean(out)) if out else np.nan


def width(x):
    """1 minus the best left-right match within 1 ms, in three bands."""
    v = []
    for a, b in ((125, 500), (500, 1000), (1000, 4000)):
        y = ss.sosfiltfilt(ss.butter(3, [a, b], "band", fs=SR, output="sos"), x, axis=1)
        n = 1102
        k = y.shape[1] // n - 1
        l = y[0, :k * n].reshape(k, n)
        e = (l**2).sum(1)
        best = np.zeros(k)
        for lag in range(-22, 23, 2):
            r = np.roll(y[1], -lag)[:k * n].reshape(k, n)
            best = np.maximum(best, np.abs((l * r).sum(1)) / np.sqrt(e * (r**2).sum(1) + 1e-20))
        w = e + 1e-12
        v.append(1 - best[w > np.percentile(w, 95) * 1e-4].mean())
    return float(np.mean(v))


def tempo(y):
    mel = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=64, fmin=40, fmax=10000)
    l = 10 * np.log10(mel @ (np.abs(librosa.stft(y, n_fft=2048, hop_length=256))**2) + 1e-5)
    o = np.maximum(np.diff(l, axis=1), 0).mean(0)
    o -= np.convolve(o, np.ones(87) / 87, "same")
    a = np.correlate(o, o, "full")[len(o) - 1:]
    k = np.arange(1, len(a))
    fr = SR / 256
    w = np.exp(-.5 * (np.log2(k / fr / .5) / .7)**2) * (k < 2 * fr)
    return float(60 * fr / k[np.argmax(a[1:] * w)])


def key(y):
    c = librosa.filters.chroma(sr=SR, n_fft=4096) @ np.abs(librosa.stft(y, n_fft=4096, hop_length=1024))
    c = (c / (c.max(0) + 1e-9)).mean(1)
    return max((np.corrcoef(np.roll(m, i), c)[0, 1], KEYS[i] + " " + n)
               for m, n in ((MAJOR, "major"), (MINOR, "minor")) for i in range(12))[1]


def timbre(y):
    """98 numbers about tone colour and movement, input of the instrument detectors."""
    y = scaled(y)
    fq = np.fft.rfftfreq(2048, 1 / SR)
    s = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    p = s**2
    l = 10 * np.log10(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=64, fmin=40, fmax=10000) @ p + 1e-6)
    m = scipy.fft.dct(l, axis=0, norm="ortho")[:24]
    o = [m[1:].mean(1), m[1:].std(1), np.diff(m, axis=1).std(1)]
    edges = [0, 200, 400, 800, 1600, 3200, 6400, 11025]
    for a, b in zip(edges, edges[1:]):
        x = np.sort(s[(fq >= a) & (fq < b)], 0)
        k = max(1, len(x) // 10)
        c = np.log(x[-k:].mean(0) + 1e-6) - np.log(x[:k].mean(0) + 1e-6)
        o.append([c.mean(), c.std()])
    flat = np.log(np.exp(np.log(p + 1e-9).mean(0)) / (p.mean(0) + 1e-9) + 1e-9)
    cen = (fq[:, None] * s).sum(0) / (s.sum(0) + 1e-9)
    fx = np.maximum(np.diff(l, axis=1), 0).mean(0)
    e = 10 * np.log10(p.sum(0) + 1e-6)
    q = s[:512:2, ::2]
    h, r = median_filter(q, (1, 15)), median_filter(q, (15, 1))
    o.append([flat.mean(), flat.std(), cen.mean() / 1000, cen.std() / 1000, fx.mean(), fx.std(), np.percentile(fx, 95), e.std(),
              np.percentile(e, 95) - np.percentile(e, 20), (q**2 * h**2 / (h**2 + r**2 + 1e-9)).sum() / (q**2).sum()])
    f = np.abs(np.fft.rfft(l - l.mean(1, keepdims=True), axis=1))
    w = np.fft.rfftfreq(l.shape[1], 512 / SR)
    o.append([f[:, (w >= a) & (w < b)].sum() / (f.sum() + 1e-9) for a, b in ((.3, 2), (2, 4), (4, 8), (8, 20))])
    return np.concatenate([np.ravel(x) for x in o]).astype(np.float32)


def singer_features(y):
    """Pitch histogram and tone colour of what is centred in the stereo mix and lasts (so not drums)."""
    n, h = 2048, 512
    fr = np.fft.rfftfreq(n, 1 / SR_VOICE)
    w = np.hanning(n)
    grid = 80 * 2**(np.arange(0, 12 * 3.4 * 4) / 48.)
    hm = np.arange(1, 11)
    wt = .85**(hm - 1)
    at = np.minimum(np.round(grid[:, None] * hm * n / SR_VOICE).astype(int), n // 2)
    between = np.round(grid[:, None] * (hm - .5) * n / SR_VOICE).astype(int).clip(0, n // 2)
    mf = np.r_[np.linspace(150, 1000, 14), np.geomspace(1100, 7600, 16)]
    bands = np.maximum(0, np.minimum((fr - mf[:-2, None]) / (mf[1:-1] - mf[:-2])[:, None],
                                     (mf[2:, None] - fr) / (mf[2:] - mf[1:-1])[:, None]))
    i = np.arange(n) + h * np.arange((len(y) - n) // h)[:, None]
    l, r = np.fft.rfft(y[i, 0] * w), np.fft.rfft(y[i, 1] * w)
    centre = np.clip(2 * (l * r.conj()).real / (abs(l)**2 + abs(r)**2 + 1e-9), 0, 1)**4
    c = abs(l + r) / 2 * centre
    med = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(c, ((4, 4), (0, 0)), mode="edge"), 9, axis=0), -1)
    c = np.minimum(c, med * 1.5)
    mg = np.sqrt(c)
    loc = np.apply_along_axis(lambda v: np.convolve(v, np.ones(41) / 41, "same"), 1, mg)
    wh = np.maximum(mg / (loc + 1e-3) - 1, 0)
    pk = np.maximum(np.maximum(wh, np.roll(wh, 1, 1)), np.roll(wh, -1, 1))
    sal = (pk[:, at] * wt).sum(2) - .5 * (pk[:, between] * wt).sum(2)
    lo = 20 * np.log10(c.sum(1) + 1e-6)
    on = lo > np.percentile(lo, 30)
    sal = sal[on]
    top = sal.max(1)
    v = top > np.percentile(top, 50)
    f = np.log2(grid[sal.argmax(1)[v]])
    hist = np.histogram(f, bins=np.linspace(np.log2(80), np.log2(80) + 3.4, 14))[0] / max(1, v.sum())
    a = np.log(c[on][v] @ bands.T + 1e-4)
    a -= a.mean(1, keepdims=True)
    return np.nan_to_num(np.r_[np.percentile(f, [10, 25, 50, 75, 90]), hist, a.mean(0), a.std(0)])


def measure_clip(job):
    y22, y16 = job
    m = y22.mean(1)
    a = signal_axes(m)
    a["melody movement"] = melody_movement(m)
    st = y22.T
    mono = st.mean(0) if st.mean(0).std() >= 1e-6 else st[0]
    return dict(axes=[a[k] for k in ORDER], space=[echo(mono), width(st)], tempo=tempo(m), key=key(m),
                timbre=np.array([timbre(m[int(s * SR):int((s + 10) * SR)]) for s in (0, 10, 20)]), voice=singer_features(y16))


# ---------------------------------------------------------------- steps 3 and 4: learned scores for one clip

def score_clip(raw, tags):
    d = learned()
    z = (np.array(raw["axes"]) - d["axes_mu"]) / d["axes_sd"]
    sp = np.nan_to_num((np.array(raw["space"]) - d["space_mu"]) / d["space_sd"])
    names = list(d["inst_names"])
    inst = np.array([apply_model(f"inst{i}_", raw["timbre"]).mean() for i in range(len(names))])
    inst = (inst - d["inst_mu"]) / d["inst_sd"]
    groups = [inst[[names.index(i) for i in g]].mean() for g in GROUPS]
    r = raw["axes"]
    x = np.array([r[0]] + list(r[2:12]) + [r[12]] + groups)
    words, plain = {}, {}
    for i, w in enumerate(d["words"]):
        v = apply_model(f"word{i}_", x)[0]
        words[str(w)] = percentile(f"word{i}_", v)
        plain[str(w)] = min(words[str(w)], float(np.searchsorted(d["word_plain_ref"][i], v) / d["word_plain_ref"].shape[1]))
    return dict(axes=np.r_[np.clip(z, -3, 3), sp], tags=tags, words=words, plain_words=plain, tempo=raw["tempo"], key=raw["key"], voice=raw["voice"],
                intense=percentile("intense_", apply_model("intense_", x)[0]), happy=percentile("happy_", apply_model("happy_", x)[0]))


def mood_words(e):
    """Percentiles of the mood and occasion words and of intense and happy, learned from the CLAP numbers of 400 labelled songs.
    Better than the axes for songs (0.83 against 0.77), but worse for solo violin and some other instrumental music, so that keeps the words of score_clip."""
    d = learned()
    v = d["mood_w"] @ (e / np.linalg.norm(e)) + d["mood_b"]
    v = [float(np.searchsorted(r, x) / len(r)) for r, x in zip(d["mood_ref"], v)]
    return dict(words={str(k): x for k, x in zip(d["words"], v)}, intense=v[-2], happy=v[-1])


FEELINGS = ["tense", "happy", "sad", "calm"]
ABOUT_SINGERS = {"mood|" + k for k in ("Sexy", "Sensual", "Slick", "Literate", "Provocative")}
LIGHT = {"mood|" + k for k in ("Joyous", "Carefree", "Cheerful", "Playful", "Happy", "Fun", "Sweet", "Innocent", "Amiable/Good-Natured", "Warm", "Relaxed",
                               "Soothing", "Gentle", "Calm/Peaceful", "Delicate", "Smooth", "Intimate", "Sensual", "Sexy")}


def feelings(e):
    """Tense, happy, sad and calm for music without a singer, as percentiles among 315 mixed pieces. Learned from piano pieces (EMOPIA),
    game music (YM2413-MDB) and songs (MERGE) together, so that it does not depend on one kind of sound."""
    v = learned()["feel_w"] @ (e / np.linalg.norm(e))
    return {k: float(np.searchsorted(r, x) / len(r)) for k, r, x in zip(FEELINGS, learned()["feel_ref"], v)}


def drop_wrong(words, feel):
    """The mood words come from pop songs, where fast means happy and no drums means gentle. In a tense part the light and soft ones are wrong."""
    return {k: 0. if k in ABOUT_SINGERS or feel["tense"] >= .6 and k in LIGHT else v for k, v in words.items()}


DARK = set("Ominous,Tense/Anxious,Somber,Sad,Melancholy,Plaintive,Malevolent,Menacing,Angry,Aggressive,Hostile,Harsh,Fierce,Belligerent,Negative,Nervous/Jittery,Confrontational,Volatile".split(","))
THREATS = {"fear", "anger", "tension", "sadness", "loneliness", "regret", "a storm", "a battlefield", "fighting"}


def is_dark(whole):
    """Does one of the strongest mood words of a sung song support a dark picture? A noisy build-up in a cheerful song easily looks like fear or a storm."""
    return any(q[0] in DARK for q in [*whole["mood"], *whole.get("bare", [])])


def is_plain(axes, tags, voice):
    """An instrumental piece without drums. Beside pop songs all of these sound weary and plaintive, so their words need another comparison."""
    names = list(learned()["tags"])
    drums = sum(tags[names.index(n)] for n in ("Drum kit", "Drum", "Snare drum", "Bass drum", "Percussion", "Hi-hat"))
    return bool(voice["label"] == "no clear singer" and axes[AXES.index("drum hits")] < 0 and drums < .12)


def singer(scores, weights, sights=None):
    """Male or female lead, only when somebody clearly sings. sights: the CLAP numbers of every part, which hear the voice best."""
    names = list(learned()["tags"])
    t = sum(w * s["tags"] for w, s in zip(weights, scores))
    sing = float(sum(t[names.index(n)] for n in ("Singing", "Rapping", "Choir", "Chant", "Humming", "A capella")))
    ratio = np.log(t[names.index("Female singing")] + 1e-4) - np.log(t[names.index("Male singing")] + 1e-4)
    p = float(sum(w / (1 + np.exp(-apply_model("female_", np.r_[s["voice"], ratio])[0])) for w, s in zip(weights, scores)))
    if sights:
        d = learned()
        parts = [np.append(e / np.linalg.norm(e) @ d["voice_w"],
                           np.log(s["tags"][names.index("Female singing")] + 1e-4) - np.log(s["tags"][names.index("Male singing")] + 1e-4))
                 for e, s in zip(sights, scores)]
        voiced = np.array([w * (.01 + sum(s["tags"][names.index(n)] for n in ("Singing", "Rapping", "Humming", "A capella")))
                           for w, s in zip(weights, scores)])
        x = np.average(parts, axis=0, weights=voiced)
        p = float(1 / (1 + np.exp(-(x[0] + d["voice_tag"] * x[1] + d["voice_b"]))))
    if sing < .04:
        return dict(label="no clear singer", female=p, singing=sing)
    label = "female or young voice" if p > .6 else "male voice" if p < .4 else "male or female not clear"
    return dict(label=label, female=p, singing=sing)


# ---------------------------------------------------------------- step 5: the text for the language model

VOICE = ["Singing", "Choir", "Yodeling", "Chant", "Mantra", "Male singing", "Female singing", "Child singing",
         "Synthetic singing", "Rapping", "Humming", "A capella", "Vocal music"]
GROW = ["Happy music", "Funny music", "Sad music", "Tender music", "Exciting music", "Angry music", "Scary music", "Soundtrack music",
        "Lullaby", "Dance music", "Wedding music", "Christmas music", "Video game music", "Theme music", "Independent music", "Orchestra",
        "Choir", "Chant", "Percussion", "Drum", "Timpani", "Brass instrument", "Bowed string instrument", "Flute", "Synthesizer",
        "Electric guitar", "Bell", "Piano", "Harp", "Plucked string instrument", "Singing", "Drum kit", "Silence"]
GUIDE = """Scale guide. Axes: 0 = average of 100 mixed pieces, +2 = far above, -2 = far below. Energy is loudness and density together. Volume is loudness alone, in LU against this song's own average (every song was set to the same loudness before measuring): 1 LU is just noticeable, a pop chorus is usually about 2 LU louder than its verse, 5 or more is dramatic. Exact style: confidence from 0 to 1. Tagger (broad music type, instruments, voice, use): confidence from 0 to 1, in brackets how unusual that is (+2 or more is a strong hint even when the confidence is low). Picture words: from a model that compares sound with words; the number says how much better the word fits than usual (2 or more is clear, 1 is weak). Learned mood words: percentile among 400 labelled Western pop songs (in instrumental pieces without drums, also among 178 pieces of that sort), rough hints only. Feeling (only for music without a singer): percentile among 315 mixed pieces, learned from labelled piano, game and pop music; tense means hurried, uneasy or embattled. High notes (only for parts without singing, first 24 s of the part): how the notes from G5 upwards are arranged; tested on piano, less sure with drums or many instruments. The tagger gives low numbers for film, orchestral and world music, so compare a part with the rest of its own song: a climax with 'Exciting music', 'Scary music' or 'Soundtrack music' growing is dramatic even if the whole song is quiet."""


def tag_sets():
    n = [str(x) for x in learned()["tags"]]
    i = n.index
    return dict(type=[x for x in n[i("Pop music"):i("Song") + 1] if x not in VOICE and x != "Song"],
                inst=n[i("Musical instrument") + 1:i("Pop music")], voice=[x for x in VOICE if x in n],
                use=n[i("Background music"):i("Scary music") + 1])


def top_tags(p, group, n):
    d = learned()
    names = [str(x) for x in d["tags"]]
    z = (np.log(p + 1e-3) - d["tag_mu"]) / d["tag_sd"]
    idx = sorted((names.index(q) for q in tag_sets()[group]), key=lambda i: -(np.log(p[i] + 1e-3) + .7 * z[i]))
    return [(names[i], float(p[i]), float(z[i])) for i in idx[:n]]


def show(tags):
    return ", ".join(f"{a} {b:.2f} ({c:+.1f})" for a, b, c in tags)


def clock(s):
    return f"{int(max(s, 0) // 60)}:{int(max(s, 0) % 60):02d}"


def growing(p, whole):
    names = [str(x) for x in learned()["tags"]]
    idx = [names.index(x) for x in GROW if x in names]
    d = np.log10(p + 2e-3) - np.log10(whole + 2e-3)
    up = [i for i in sorted(idx, key=lambda i: -d[i]) if d[i] > .2 and p[i] > .006][:5]
    down = [i for i in sorted(idx, key=lambda i: d[i]) if d[i] < -.2 and whole[i] > .006][:3]
    return ([names[i] + (f" (x{10**d[i]:.0f})" if 10**d[i] >= 2 else "") for i in up], [names[i] for i in down])


def height_word(m):
    return "high" if m > 69 else "low" if m < 57 else "middle"


def write_text(res):
    w = res["whole"]
    o = [GUIDE, "", f"SONG   length {clock(res['length'])}",
         f"  WHOLE SONG: about {w['tempo']:.0f} beats per minute (may be double or half); most likely key {w['key']}; "
         f"{w['range']:.0f} LU between loud and soft passages (steady pop about 5, film music or classical often over 12)",
         "  axes: " + "; ".join(f"{a} {v:+.1f}" for a, v in w["axes"].items()),
         *(["  exact style: " + ", ".join(f"{a} {v:.2f}" for a, v in w["style"])] if w.get("style") else []),
         "  broad music type: " + show(w["type"]), "  instruments: " + show(w["instruments"]),
         "  voice: " + show(w["voice"]) + f"; singer check: {w['singer']['label']}", "  use or mood: " + show(w["use"]),
         *(["  feeling, for music without a singer: " + ", ".join(f"{k} {100 * v:.0f}" for k, v in w["feel"].items())] if w.get("feel") else []),
         ("  mood words (average of all parts): " if w.get("plain") else
          f"  more intense than {100 * w['intense']:.0f}% and happier than {100 * w['happy']:.0f}% of labelled songs; mood words (average of all parts): ")
         + ", ".join(f"{a} {100 * v:.0f}" for a, v in w["mood"]) + "; occasion words: "
         + ", ".join(f"{a} {100 * v:.0f}" for a, v in w["occasion"]),
         *(["  music without the voice (the voice was taken out by software; compared with songs treated in the same way): mood words "
            + ", ".join(f"{a} {100 * v:.0f}" for a, v in w["bare"])
            + ("; words that come mainly from the voice: " + ", ".join(f"{a} ({100 * u:.0f} with the voice, {100 * v:.0f} without)" for a, u, v in w["from_voice"])
               if w["from_voice"] else "; no mood word comes mainly from the voice")] if w.get("bare") else []),
         *([f"  melody height: around {note_name(w['melody'])}, {height_word(w['melody'])}"] if w.get("melody") else []),
         *(["  picture words: " + ", ".join(f"{a} {v:.1f}" for a, v in w["pictures"])] if w.get("pictures") else []),
         *([f"  how much it changes: very little, only {w['change']:.1f} LU between its softer and louder stretches, so no part is a real climax or a turning point"] if w.get("even") else []),
         *([f"  sudden rise: at {clock(w['outbreak'][1])} the music jumps up by {w['outbreak'][0]:.0f} LU to near its loudest, more suddenly than anywhere in "
           f"{100 * w['outbreak'][2]:.0f}% of 100 pop songs"] if w["outbreak"][2] >= .9 else []),
         *([f"  sudden hush: at {clock(w['hush'][1])} the music drops by {w['hush'][0]:.0f} LU from near its loudest, more suddenly than anywhere in "
           f"{100 * w['hush'][2]:.0f}% of 100 pop songs"] if w["hush"][2] >= .9 else []),
         *([f"  grandeur: grander than {100 * w['grand']:.0f}% of about 230 mixed pieces"] if w.get("grand") is not None else []),
         *(["  origin: sounds like a traditional East Asian recording (China, Korea or Japan; the check cannot tell which)"] if w.get("east", 0) > .5 else []),
         "  PARTS, in order (cut where the music changes; energy is relative to this song, 0 = its average)"]
    for p in res["parts"]:
        back = "" if p.get("like") is None else f"this part comes back: it sounds like the part at {clock(res['parts'][p['like']]['start'])}; "
        sight = "".join("; picture words: " + ", ".join(f"{a} {v:.1f}" for a, v in p["pictures"]) for _ in [0] if p.get("pictures"))
        size = f"; {'grander' if p['grand'] > 0 else 'smaller'} than the whole song ({p['grand']:+.1f})" if abs(p.get("grand") or 0) >= .5 else ""
        feel = "; feeling: " + ", ".join(f"{k} {100 * v:.0f}" for k, v in p["feel"].items()) if p.get("feel") and not p.get("applause") else ""
        most = max(res["parts"], key=lambda q: q["feel"]["tense"]) if feel else None
        if p is most and p["feel"]["tense"] >= .7 and p["feel"]["tense"] - w["feel"]["tense"] >= .1:
            feel += " (the tensest part of the piece)"
        if not feel and not p.get("applause") and not p.get("mood") and w.get("mood") and p["short"]:
            feel = "; mood not measured (too short), so take it from the parts beside it"
        feel += "".join("; mood words: " + ", ".join(f"{a} {100 * v:.0f}" for a, v in p["mood"]) for _ in [0] if p.get("mood"))
        if p.get("bare") is not None:
            feel += "; mood words without the voice: " + ", ".join(f"{a} {100 * v:.0f}" for a, v in p["bare"]) if p["bare"] else "; almost nothing but the voice here" if p.get("alone") else ""
        rise = p["melody"] - w["melody"] if p.get("melody") and w.get("melody") else 0
        line = f"; melody {'higher' if rise > 0 else 'lower'} than in the whole song, around {note_name(p['melody'])}" if abs(rise) >= 4 else ""
        move = "growing" if p["slope"] > .3 else "fading" if p["slope"] < -.3 else "level"
        diff = ", ".join(f"{'more' if v > 0 else 'less'} {a} ({v:+.1f})" for a, v in p["compared"]) or "similar"
        v = p["volume"]
        loud = f"volume {v['level']:+.0f} LU".replace("-0 LU", "0 LU").replace("+0 LU", "0 LU")
        loud += f", {'jumps up' if v['step'] > 0 else 'drops'} by {abs(v['step']):.0f} LU at the start" if abs(v["step"]) >= 2 else ""
        loud += f", {'rises' if v['change'] > 0 else 'sinks'} by {abs(v['change']):.0f} LU inside the part" if abs(v["change"]) >= 2 else ""
        o.append(f"  [{clock(p['start'])} to {clock(p['end'])}] {p['role'].upper()}{' (softer than the climax before it, but at least as tense)' if p['role'] == 'climax goes on' else ''}{' (applause of a live audience: not part of the music)' if p.get('applause') else ' (short, details less sure)' if p['short'] else ''}: {back}"
                 f"energy {p['energy']:+.1f}, {move}{', with a near-silence' if p['pause'] else ''}; {loud}; compared with the whole song: {diff}{line}{high_words(p.get('small'))}{feel}; "
                 f"instruments: {show(p['instruments'])}; voice: {show(p['voice'])}; type: {show(p['type'])}; "
                 f"tags that grow here: {', '.join(p['grow']) or 'none'}; tags that shrink: {', '.join(p['shrink']) or 'none'}{size}{sight}")
    return "\n".join(o)


PROMPT = """Below are measurements of one piece of music: first the whole song, then its parts in order. You cannot hear it. Use the measurements and your own knowledge of music to write what a listener would feel and picture. Read all the parts first, decide on one story for the whole piece, then let the story follow the parts.

Rules
- Before you choose, think silently of five scenes in five different kinds of place, with five different kinds of event, and compare each with the measurements. Take the one that fits best, not the one that came first. Tension does not have to mean a disaster, a rescue or a danger to life: it can also be haste, a decision, a quarrel, a contest, difficult work, a secret or a change that cannot be stopped. A catastrophe is only right if nothing else fits as well.
- One concrete scene with who, where and what is happening, in plain words. The same people and place carry through all the parts.
- The scene is what the music makes a listener imagine, not the making of the music. Do not write about a band, a concert, a singer or somebody playing or humming the tune, and do not turn the listed instruments into objects in the scene. A dance floor or a party is fine if the music is clearly made for dancing.
- The events must really happen to the people in the scene. Do not let them watch a show, a film, a planetarium, a light display or a screen, and do not make it a dream or a game that ends without a trace: a big change in the music changes something for them, such as what they lose, find, decide or face.
- Events must match the changes in the music, in size as well as in direction. If the song is said to change very little, nothing striking happens: the people go on with what they are doing, and only small things change from part to part, without arrivals, surprises or outbursts.
- The names of the parts come mainly from loudness and density: a climax is the fullest place, not always the most emotional one, and a rise or a transition says nothing about the feeling. A part named "climax goes on" belongs to the climax before it: the struggle or excitement is not over, even though the sound is softer.
- Place, season and weather must fit how busy, loud and bright the music is, not one instrument. Bells alone do not mean snow or Christmas, for example: quiet snow needs quiet, soft music with few notes. If nothing points to a season, leave it out.
- For the genre, trust the exact style first: it comes from a model that knows 519 styles, J-pop, K-pop and many regional ones included. The broad music type comes from a mostly Western list and is only support. Both describe the sound and the culture it belongs to, not the subject of the story. Do not take people or objects from a cliché about a genre or a country, such as a motorbike for loud rock or cherry blossoms for J-pop.
- The picture words are hints for the kind of place, light, movement and feeling. Follow a clear one, but turn it into a scene of your own instead of copying the words, and drop weak ones that do not fit the rest. In pop, rock and dance music, words like anger, triumph, hero or battlefield mostly mean energy and drive, so do not turn such a song into a war.
- The average mood of a song can hide its contrasts. Follow the mood words of each part, and let the part that comes back, usually with the opening, set the main feeling of the story.
- If a feeling line is given, nobody sings, and it counts more than the mood words. Where tense is high (70 or more) and clearly above calm, something is at stake: the event there is hurried, uneasy or a struggle, even if the sound is light, quick or pretty, and not a cheerful bustle. Tense and happy both high means drive with something at stake, not carefree joy. Compare the parts: the tensest part is the hardest moment for the people in the scene. If a part is called ominous, tense or fearful, keep that in the scene and do not comfort it away at once.
- The mood words were learned from sung pop songs. If nobody clearly sings, they are only rough hints: happy words such as carefree, exciting or joyous together with a minor key and a strong beat mostly mean drive and movement, so think of a journey, a chase, a duty or a brave departure before a picnic, and let the grandeur, the key and the style decide how serious it is.
- The mood words of the full song lean towards sweet, innocent and happy when the voice is high, because of the songs they were learned from. If words for the music without the voice are given, they describe the world of the scene and what happens in it; the voice describes the person in the middle of it. Words that come mainly from the voice may make that person young, gentle or brave, but they must not make the scene sweet, playful or carefree.
- The height of the melody and the voice hint at who the picture is about. A high melody (over about A4) suits somebody young or light, such as a child or a young woman, and rarely an old man; a low one suits somebody older, larger or heavier. The figure still has to fit the mood and the style.
- The high notes, if described, tell how the small and bright things in the scene move. Notes in an unbroken row go on without stopping. Silence between the notes means that things happen one by one, with waiting in between. The same note again ticks or insists. A very fast row is a flurry of tiny movements. Two songs with equally high notes can look quite different because of this. Let something in the scene move like that, and choose yourself what it is.
- A sudden rise, if one is listed, is the turning point of the story: something happens there that is much bigger than anything before it. It has the mood of the part where it happens. In a bright song it is a burst of joy, energy or freedom, and it only brings danger or bad weather if the mood or feeling there is tense or dark. What comes after it keeps the marks of it.
- Volume is not feeling. Follow the volume and how it changes, but take the mood only from the mood words and the feeling line. A slow rise is something that builds up or comes closer, a slow fall is something that moves away or settles, a sudden hush is a moment where something pauses or is held back. If a part only gets softer or lower while its mood stays the same, the people stay in the same mood too: a cheerful song that gets soft takes a breath and does not turn sad or gloomy. Something is lost or ends only if the mood or the feeling changes as well. Small changes of 1 or 2 LU need no event of their own.
- A solo instrument is not lonely or sad by itself, and a slow accompaniment does not make a lively melody sad. Take the feeling from the mood words, the key, the speed and the short notes together. Many short notes in a major key can be a dance, a feast or children playing.
- Grandeur tells how large the picture should be. A very grand song (over about 90%) needs something vast, solemn or powerful, on the scale of a landscape, a city or a whole people, even when it is slow and quiet. From about 80% the scene opens up: put it outdoors or in a very large space, even if only one or two people are in it and even if a picture word names a room. The exception is music clearly made for dancing, where the dance floor can be the large space. Between about 40% and 80% it decides nothing, so choose the size that fits the style. A song with low grandeur stays small and close.
- Quiet, slow or sad music does not have to mean somebody alone in a room at night. Before you use that picture, think of two other places and other company (a couple, a family, friends, a crowd seen from afar), and keep the room only if low grandeur, little echo and the picture words all point to it. Let the size grow and shrink with the parts.
- The measurements often miss which country a modern production comes from, so a missing origin does not mean that the music is Western. If an origin is given, the place and time may follow it.
- If a part comes back, let something of the earlier picture come back too (the place, the action or the light), changed by what has happened in between.
- Use the singer check for the main person's gender only if somebody clearly sings. If it is unclear, do not guess.
- If a part is marked as applause of a live audience, the people clapping are not in the scene. Give this part one quiet closing sentence that keeps the mood of the part before it, and do not turn it into a celebration or a happy end.
- If a part says its details are less sure, rely on its energy more than on its details.
- Do not mention numbers or measurements in the images, and do not try to name the song.

Answer with JSON only, in this form, with exactly one entry in "parts" for each part, in the same order:
{"type": "genre and likely instruments, one line", "reading": "2 to 3 sentences, written before you think of a scene: how the music moves, how it feels, and what changes most", "image": "2 to 3 sentences: the whole scene and the main feeling", "parts": ["one sentence for each part"]}
Write all values in LANGUAGE.
"""


LANGUAGES = dict(en="English", zh="Simplified Chinese", ja="Japanese")


def build_prompt(text, language="English"):
    return PROMPT.replace("LANGUAGE", language) + "\n" + text


def ask_model(prompt):
    """Send the prompt to a language model. Settings come from the environment, see README."""
    import urllib.request
    key_ = os.environ.get("LLM_API_KEY")
    if not key_:
        raise RuntimeError("LLM_API_KEY is not set")
    base = os.environ.get("LLM_BASE_URL", "https://api.anthropic.com").rstrip("/")
    model = os.environ.get("LLM_MODEL", "claude-opus-5-6")
    if "anthropic.com" in base:
        url, head = base + "/v1/messages", {"x-api-key": key_, "anthropic-version": "2023-06-01"}
        body = dict(model=model, max_tokens=8000, messages=[dict(role="user", content=prompt)])
    else:   # any service with an OpenAI-style chat interface
        url, head = base + "/chat/completions", {"Authorization": "Bearer " + key_}
        body = dict(model=model, messages=[dict(role="user", content=prompt)])
    rq = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **head})
    with urllib.request.urlopen(rq, timeout=180) as r:
        a = json.load(r)
    return "".join(c.get("text", "") for c in a["content"]) if "content" in a else a["choices"][0]["message"]["content"]


def parse_story(answer, n_parts):
    s = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
    s = dict(type=str(s.get("type", "")), reading=str(s.get("reading", "")), image=str(s["image"]), parts=[str(x) for x in s["parts"]])
    if len(s["parts"]) != n_parts:
        raise ValueError("The language model returned the wrong number of parts.")
    return s


# ---------------------------------------------------------------- everything together

def clip_of(y, sr, start, end):
    """The middle 30 s of a part; shorter parts are looped with a soft join."""
    d = end - start
    a = start + max(0, (d - CLIP) / 2)
    y = y[int(a * sr):int((a + min(d, CLIP)) * sr)]
    f = sr // 20
    z = y
    ramp = np.linspace(0, 1, f)[:, None]
    while len(z) < CLIP * sr:
        z = np.r_[z[:-f], z[-f:] * (1 - ramp) + y[:f] * ramp, y[f:]]
    return z[:CLIP * sr].astype(np.float32)


def steps(y22, y32, y16, y44):
    """The whole measurement as a generator. It asks its driver for heavy jobs. ("conv", piece) and ("clips", list) need an answer at once.
    ("style", piece), ("picture", piece) and ("note" or "onset", piece) may run on the side; "collect" asks for all their answers in order, or None if a model is missing."""
    # every song gets the same loudness first, the usual one of the songs that the models learned from
    level = volume_curve(y22, SR)
    loudness = integrated(level)
    gain = 10**((TARGET - loudness) / 20) if level.max() > 1e-9 else 1
    y22, y32, y16, y44 = (y * gain for y in (y22, y32, y16, y44))
    for c in style_inputs(y16.mean(1)):
        yield "style", c, 0
    m = []
    x = log_mel(y32.mean(1))
    todo = list(chunks(x))
    for i, (c, a, b) in enumerate(todo):
        out = yield "conv", c, i / len(todo)
        m.append(np.asarray(out)[a:b])
    m = np.concatenate(m)
    found = yield "collect", None, 0
    exact = styles(None if found is None else np.mean(found, 0))
    yield "cut", None, 0
    parts, info = cut(y22, y32, m)
    of = []
    for i, c in picture_inputs(y44, parts):
        of.append(i)
        yield "picture", c, 0
    notes = note_map(y22.mean(1))
    back = find_returns(notes, y22.mean(1), parts)
    raws = yield "clips", [(clip_of(y22, SR, p["start"], p["end"]), clip_of(y16, SR_VOICE, p["start"], p["end"])) for p in parts], 0
    found = yield "collect", None, 0
    sights = None if found is None else [np.mean([e / np.linalg.norm(e) for i, e in zip(of, found) if i == k], 0) for k in range(len(parts))]
    of = []
    for i, c in note_inputs(y22.mean(1), parts):
        of.append(i)
        yield "note", c, 0
    heard = yield "collect", None, 0
    high = [None] * len(parts) if heard is None else [
        melody_height([f for i, f in zip(of, heard) if i == k]) if k in of else None for k in range(len(parts))]
    top = None if heard is None else melody_height(heard)
    feel = np.array([p["end"] - p["start"] for p in parts])
    feel = sum(a * e for a, e in zip(feel / feel.sum(), sights)) if sights else None
    ref = learned()["grand_ref"]
    scores = []
    for p, r in zip(parts, raws):
        d = p["end"] - p["start"]
        at = p["start"] + max(0, (d - CLIP) / 2) + np.arange(.16, CLIP, .32) % min(d, CLIP)
        scores.append(score_clip(r, np.mean([pooled(m, at[k:k + 31])[0] for k in (0, 31, 62)], 0)))
    w = np.array([p["end"] - p["start"] for p in parts])
    w = w / w.sum()
    mean = lambda f: sum(a * np.asarray(f(s)) for a, s in zip(w, scores))
    ax, tg = mean(lambda s: s["axes"]), mean(lambda s: s["tags"])
    voice = singer(scores, w, sights)
    plain = is_plain(ax, tg, voice)
    words = "plain_words" if plain else "words"
    if sights and voice["label"] != "no clear singer":
        for s, e in zip(scores, sights):
            s.update(mood_words(e))
    small = [None] * len(parts)
    if heard is not None:
        sung = voice["label"] != "no clear singer"
        of = []
        for i, c in high_inputs(y22.mean(1), parts, [not sung or top_tags(s["tags"], "voice", 1)[0][2] < 0 for s in scores]):
            of.append(i)
            yield "onset", c, 0
        got = yield "collect", None, 0
        if got is not None:
            small = [high_pattern([f for j, f in zip(of, got) if j == k], min(24, p["end"] - p["start"])) if k in of else None for k, p in enumerate(parts)]
    felt = [feelings(e) for e in sights] if sights and voice["label"] == "no clear singer" else None
    if felt:
        for s, f in zip(scores, felt):
            s[words] = drop_wrong(s[words], f)
    bare = None         # what is left of the mood when nobody sings
    if sights and voice["label"] != "no clear singer":
        of, z, gain, pieces = voice_inputs(y44, parts)
        for c in pieces:
            yield "voice", c, 0
        got = yield "collect", None, 0
        if got is not None:
            still, left = without_voice(z, gain, got)
            left = [float(np.mean([v for j, v in zip(of, left) if j == k])) for k in range(len(parts))]
            for k, x in enumerate(still):
                for _, c in picture_inputs(x, [dict(start=0, end=7)]):
                    yield "picture", c, 0
            got = yield "collect", None, 0
            if got is not None:
                bare = [bare_words(np.mean([e / np.linalg.norm(e) for j, e in zip(of, got) if j == k], 0)) if left[k] >= .1 else None for k in range(len(parts))]
                if sum(a for a, b in zip(w, bare) if b) < .4:
                    bare = None
    word = lambda pre: sorted(((str(k)[len(pre) + 1:], float(mean(lambda s: s[words][k]))) for k in scores[0]["words"]
                               if k.startswith(pre + "|")), key=lambda x: -x[1])[:6]
    whole = dict(style=exact, melody=top, tempo=float(np.median([s["tempo"] for s in scores])), key=song_key(notes), range=round(loudness_range(y32, SR_TAG), 1),
                 plain=plain, pictures=picture_words(feel, plain=plain) if sights else [], grand=float(np.mean(ref < grandeur(feel))) if sights else None,
                 east=round(east_asian(found), 2) if sights else 0,
                 axes={a: round(float(v), 2) for a, v in zip(AXES, ax)}, type=top_tags(tg, "type", 7), instruments=top_tags(tg, "inst", 8),
                 voice=top_tags(tg, "voice", 3), use=top_tags(tg, "use", 3), singer=voice,
                 intense=float(mean(lambda s: s["intense"])), happy=float(mean(lambda s: s["happy"])), mood=word("mood"), occasion=word("occasion"))
    if felt:
        whole["feel"] = {k: round(sum(a * f[k] for a, f in zip(w, felt)), 2) for k in FEELINGS}
    if bare:
        names = [k for k in bare[int(np.argmax([b is not None for b in bare]))] if k.startswith("mood|")]
        full, rest = ({k: sum(a * f[k] for a, f, b in zip(w, group, bare) if b) / sum(a for a, b in zip(w, bare) if b) for k in names}
                      for group in ([s["words"] for s in scores], [b or {} for b in bare]))
        whole["bare"] = [(k[5:], round(v, 2)) for k, v in sorted(rest.items(), key=lambda x: -x[1])[:7]]
        whole["from_voice"] = [(k[5:], round(full[k], 2), round(rest[k], 2)) for k in sorted(names, key=lambda k: rest[k] - full[k])[:5]
                               if full[k] >= .6 and full[k] - rest[k] >= .2]
    out = []
    for i, (p, s) in enumerate(zip(parts, scores)):
        d = s["axes"] - ax
        # loud-soft range and repetition mean little for short, looped parts
        cmp_ = [(AXES[a], round(float(d[a]), 2)) for a in np.argsort(-abs(d))[:7] if abs(d[a]) >= .4 and a not in (6, 11)]
        up, down = growing(s["tags"], tg)
        mood = [(str(k)[5:], float(v)) for k, v in sorted(s[words].items(), key=lambda x: -x[1]) if k.startswith("mood|") and v >= .7][:5]
        if p["end"] - p["start"] < 15:      # learned from clips of 30 s; on shorter, looped stretches the words jump around
            mood = []
        only = None if not bare else [] if bare[i] is None else [(k[5:], v) for k, v in sorted(bare[i].items(), key=lambda x: -x[1]) if k.startswith("mood|") and v >= .7][:5]
        if only and p["end"] - p["start"] < 9:
            only = None
        out.append(dict(role=p["role"], like=back[i], feel={k: round(v, 2) for k, v in felt[i].items()} if felt else None, mood=mood, bare=only, alone=bool(bare and bare[i] is None), melody=high[i], small=small[i], pictures=picture_words(sights[i], 1.2, 4, plain) if sights else [],
                        grand=round((grandeur(sights[i]) - grandeur(feel)) / float(ref.std()), 2) if sights else None, start=round(p["start"] - info["t0"], 1), end=round(p["end"] - info["t0"], 1),
                        energy=round(p["energy"], 2), volume={k: round(v, 1) for k, v in part_volume(level, loudness, p["start"], p["end"]).items()}, slope=round(p["slope"], 2), pause=bool(p["quietest"] < -35 and 0 < i < len(parts) - 1),
                        short=bool(p["end"] - p["start"] < 11), compared=cmp_, instruments=top_tags(s["tags"], "inst", 5),
                        voice=top_tags(s["tags"], "voice", 1), type=top_tags(s["tags"], "type", 2), grow=up, shrink=down))
    if voice["label"] != "no clear singer" and not is_dark(whole):
        for p in [whole, *out]:
            p["pictures"] = [q for q in p["pictures"] if q[0] not in THREATS]
    rise, at = outbreak(y22, SR)
    whole["outbreak"] = [round(rise, 1), round(at - info["t0"], 1), float(np.mean(learned()["rise_ref"] < rise))]
    fall, at = outbreak(y22, SR, True)
    whole["hush"] = [round(fall, 1), round(at - info["t0"], 1), float(np.mean(learned()["fall_ref"] < fall))]
    clap = [str(x) for x in learned()["tags"]].index("Applause")
    for p, s in zip(out, scores):
        p["applause"] = bool(s["tags"][clap] >= .3)
        if p["applause"]:       # a live recording: the crowd would look like a happy end
            p["pictures"], p["mood"], p["small"], p["grow"] = [], [], None, []
    whole["change"] = round(unevenness(level), 1)
    whole["even"] = bool(plain and whole["change"] < 3 and whole["outbreak"][2] < .9 and whole["hush"][2] < .9)
    correct_names(out, whole)
    res = dict(length=round(info["t1"] - info["t0"], 1), offset=round(info["t0"], 1), whole=whole, parts=out, energy=info["curve"])
    res["text"] = write_text(res)
    res["prompts"] = {k: build_prompt(res["text"], v) for k, v in LANGUAGES.items()}
    return res


def analyse(path, progress=lambda step, share: None):
    """Run all steps on this computer. Returns plain numbers, names and the finished text."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    progress("read", 0)
    g = steps(read(path, SR), read(path, SR_TAG), read(path, SR_VOICE), read(path, SR_PICTURE).mean(1))
    answer, side = None, []
    while True:
        try:
            kind, job, share = g.send(answer)
        except StopIteration as e:
            progress("done", 1)
            return e.value
        answer = None
        if kind == "conv":
            progress("cut", share)
            answer = session().run(None, {"x": job})[0][0].T
        elif kind in ("style", "picture", "note", "onset", "voice"):
            name, use, key = dict(style=("styles", style_session, "melspectrogram"), picture=("pictures", picture_session, "mel"),
                                  note=("notes", note_session, "serving_default_input_2:0"),
                                  onset=("notes", note_session, "serving_default_input_2:0"), voice=("voice", voice_session, "x"))[kind]
            side.append(use().run({"note": ["StatefulPartitionedCall:1"], "onset": ["StatefulPartitionedCall:2"]}.get(kind), {key: job})[0][0] if (MODEL / f"{name}.onnx").exists() else None)
        elif kind == "collect":
            answer = None if not side or any(x is None for x in side) else side
            side = []
        elif kind == "clips":
            if not hasattr(analyse, "pool"):
                analyse.pool = ProcessPoolExecutor(int(os.environ.get("PIPE_WORKERS", min(4, os.cpu_count() or 1))),
                                                   mp_context=multiprocessing.get_context("spawn"))
            answer = []
            for r in analyse.pool.map(measure_clip, job):
                answer.append(r)
                progress("measure", len(answer) / len(job))


def main():
    ap = argparse.ArgumentParser(description="Cut a song into parts, measure it and write the text for a language model.")
    ap.add_argument("song")
    ap.add_argument("--story", action="store_true", help="also ask a language model for the moving story")
    ap.add_argument("--language", default="English")
    ap.add_argument("--json", help="save all results to this file")
    a = ap.parse_args()
    res = analyse(a.song, lambda s, x: print(f"\r{s} {100 * x:.0f}%   ", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(build_prompt(res["text"], a.language))
    if a.story:
        res["story"] = parse_story(ask_model(build_prompt(res["text"], a.language)), len(res["parts"]))
        print("\n" + res["story"]["image"])
        for p, t in zip(res["parts"], res["story"]["parts"]):
            print(f"{clock(p['start'])} {p['role']}: {t}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
    analyse.pool.shutdown()


if __name__ == "__main__":
    main()
