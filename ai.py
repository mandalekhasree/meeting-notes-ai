import os
import re
import json
import time
import tempfile
import subprocess
from dotenv import load_dotenv
from transcribe import TRIGGERS

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def keyword_check(text):
    lower = text.lower()
    return any(word in lower for word in TRIGGERS)


def fallback(sentences):
    return [(keyword_check(t), t if keyword_check(t) else "") for t in sentences]


def analyze(sentences):
    if not sentences:
        return []
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return fallback(sentences)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(sentences))
        prompt = (
            "Below are numbered sentences from a meeting between a software "
            "team and a client. The sentences may be in English, Telugu, "
            "Hindi, Tamil or another language, and the transcript may "
            "contain small speech-recognition mistakes. Find the sentences "
            "where the client asks for a change, addition, removal or fix "
            "to the software or product. Use the nearby sentences as "
            "context, because a request can be split across sentences. "
            "Reply ONLY with a JSON list like "
            '[{"index": 3, "summary": "Change button color to blue"}]. '
            "Each summary must be under 12 words and start with a verb. "
            "Write every summary in English, even if the meeting is in "
            "another language. "
            "If there are no requests, reply [].\n\n" + numbered
        )
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )
        clean = response.text.replace("```json", "").replace("```", "").strip()
        found = {int(item["index"]): item["summary"] for item in json.loads(clean)}
        print("AI found", len(found), "change request(s)")
        return [(i in found, found.get(i, "")) for i in range(len(sentences))]
    except Exception as e:
        print("AI error, using keywords instead:", e)
        return fallback(sentences)


def build_prompt(language_name, translate):
    if translate:
        task = "Translate the speech into English."
    else:
        task = "Write the speech in its original language and script."
    return (
        "Transcribe this audio carefully. The speaker is using "
        + language_name + ". " + task + " "
        "Output one line per sentence in exactly this format: "
        "MM:SS | text. Use the real time in the audio where each "
        "sentence starts. Do not add any other text, notes or "
        "headings. If there is no speech, output nothing."
    )


def parse_rows(text):
    rows = []
    for line in text.splitlines():
        m = re.match(r"^\W*(\d+):(\d{2})(?::(\d{2}))?\s*\|\s*(.+)$", line.strip())
        if not m:
            continue
        a, b, c, body = m.groups()
        if c is None:
            seconds = int(a) * 60 + int(b)
        else:
            seconds = int(a) * 3600 + int(b) * 60 + int(c)
        rows.append((seconds, body.strip()))
    return rows


def transcribe_with_gemini(path, language_name, translate):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    mp3 = None
    try:
        from google import genai

        fd, mp3 = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-vn", "-ac", "1",
             "-ar", "16000", "-b:a", "48k", mp3],
            check=True, capture_output=True,
        )

        client = genai.Client(api_key=api_key)
        uploaded = client.files.upload(file=mp3)
        while uploaded.state is not None and uploaded.state.name == "PROCESSING":
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[uploaded, build_prompt(language_name, translate)],
        )
        rows = parse_rows(response.text)

        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass

        return rows if rows else None
    except Exception as e:
        print("Gemini transcription error, using Whisper instead:", e)
        return None
    finally:
        if mp3 and os.path.exists(mp3):
            os.remove(mp3)


def transcribe_clip_with_gemini(wav_bytes, language_name, translate):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                build_prompt(language_name, translate),
            ],
        )
        rows = parse_rows(response.text)
        if rows:
            return rows
        text = response.text.strip()
        return [(0, text)] if text else None
    except Exception as e:
        print("Gemini live error, using Whisper text instead:", e)
        return None