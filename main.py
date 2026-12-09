import io
import os
import wave
import tempfile
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps, VadOptions
from transcribe import download_audio, format_time
from ai import analyze, transcribe_with_gemini, transcribe_clip_with_gemini

app = FastAPI()
model = WhisperModel("small", compute_type="int8")
SAMPLE_RATE = 16000
sessions = {}

LANGUAGE_NAMES = {
    "auto": "an unknown language (detect it yourself)",
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ar": "Arabic",
    "ja": "Japanese",
    "zh": "Chinese",
}


def make_lines(rows):
    results = analyze([text for _, text in rows])
    lines = []
    for (sec, text), (change, summary) in zip(rows, results):
        lines.append({
            "time": format_time(sec),
            "text": text,
            "change": change,
            "summary": summary,
        })
    return lines


def transcribe_path(path, language="auto", translate=False):
    lang = None if language == "auto" else language
    task = "translate" if translate else "transcribe"
    segments, _ = model.transcribe(
        path, vad_filter=True, language=lang, task=task
    )
    return [(s.start, s.text.strip()) for s in segments if s.text.strip()]


def get_rows(path, language, translate):
    if language != "en":
        name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["auto"])
        rows = transcribe_with_gemini(path, name, translate)
        if rows:
            print("Transcribed with Gemini")
            return rows
    print("Transcribed with Whisper")
    return transcribe_path(path, language, translate)


def to_wav_bytes(audio):
    pcm16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm16.tobytes())
    return bio.getvalue()


def live_english(s, is_final):
    buf = s["buf"]
    dur = len(buf) / SAMPLE_RATE
    segments, _ = model.transcribe(buf, vad_filter=True, language="en")
    segs = [(x.start, x.end, x.text.strip()) for x in segments if x.text.strip()]

    flush = is_final or dur > 25
    done = []
    for st, en, tx in segs:
        if flush or en < dur - 1.0:
            done.append((st, en, tx))
        else:
            break

    base = s["base"]
    if flush or (not segs and dur > 5):
        cut = len(buf)
    elif done:
        cut = int(done[-1][1] * SAMPLE_RATE)
    else:
        cut = 0

    s["buf"] = buf[cut:]
    s["base"] = base + cut / SAMPLE_RATE
    return [(base + st, tx) for st, en, tx in done]


def live_other(s, is_final, language, translate):
    buf = s["buf"]
    dur = len(buf) / SAMPLE_RATE

    # Find speech and pauses without caring about the language
    opts = VadOptions(min_silence_duration_ms=500, speech_pad_ms=200)
    chunks = get_speech_timestamps(buf, vad_options=opts, sampling_rate=SAMPLE_RATE)

    if not chunks:
        if is_final or dur > 6:
            s["base"] += dur
            s["buf"] = buf[:0]
        return []

    first = chunks[0]["start"]
    last = chunks[-1]["end"]
    paused = (last / SAMPLE_RATE) < (dur - 0.7)
    force = is_final or dur > 25
    if not (paused or force):
        return []

    start = max(0, first - int(0.2 * SAMPLE_RATE))
    end = min(len(buf), last + int(0.3 * SAMPLE_RATE))
    clip = buf[start:end]

    base = s["base"]
    cut = len(buf) if force else end
    s["buf"] = buf[cut:]
    s["base"] = base + cut / SAMPLE_RATE
    clip_offset = base + start / SAMPLE_RATE

    name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["auto"])
    got = transcribe_clip_with_gemini(to_wav_bytes(clip), name, translate)
    if got:
        print("Live chunk transcribed with Gemini")
        return [(clip_offset + sec, tx) for sec, tx in got]

    print("Live chunk transcribed with Whisper (fallback)")
    lang = None if language == "auto" else language
    task = "translate" if translate else "transcribe"
    segments, _ = model.transcribe(clip, vad_filter=True, language=lang, task=task)
    return [(clip_offset + x.start, x.text.strip())
            for x in segments if x.text.strip()]


@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/youtube")
def youtube(url: str = Form(...), language: str = Form("auto"),
            translate: str = Form("0")):
    audio = download_audio(url)
    try:
        rows = get_rows(audio, language, translate == "1")
    finally:
        if os.path.exists(audio):
            os.remove(audio)
    return {"lines": make_lines(rows)}


@app.post("/upload")
def upload(file: UploadFile = File(...), language: str = Form("auto"),
           translate: str = Form("0")):
    suffix = os.path.splitext(file.filename)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(file.file.read())
        path = f.name
    try:
        rows = get_rows(path, language, translate == "1")
    finally:
        os.remove(path)
    return {"lines": make_lines(rows)}


@app.post("/live")
def live(session: str = Form(...), final: str = Form("0"),
         language: str = Form("auto"), translate: str = Form("0"),
         file: UploadFile = File(...)):
    raw = file.file.read()
    s = sessions.setdefault(
        session, {"buf": np.zeros(0, dtype=np.float32), "base": 0.0}
    )
    if raw:
        s["buf"] = np.concatenate([s["buf"], np.frombuffer(raw, dtype=np.float32)])

    dur = len(s["buf"]) / SAMPLE_RATE
    is_final = final == "1"

    if len(s["buf"]) == 0 or (dur < 2 and not is_final):
        if is_final:
            sessions.pop(session, None)
        return {"lines": []}

    if language == "en":
        rows = live_english(s, is_final)
    else:
        rows = live_other(s, is_final, language, translate == "1")

    if is_final:
        sessions.pop(session, None)
    return {"lines": make_lines(rows)}