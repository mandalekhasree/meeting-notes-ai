import sys
import uuid
import yt_dlp
from faster_whisper import WhisperModel

TRIGGERS = [
    "change", "add", "remove", "update", "replace", "fix",
    "instead", "should be", "can you", "could you", "please",
    "i want", "i need", "we need", "make it", "move", "bigger",
    "smaller", "color", "colour", "delete", "rename",
]


def download_audio(url):
    name = "audio_" + uuid.uuid4().hex[:8]
    options = {
        "format": "bestaudio[format_note*=original]/bestaudio/best",
        "outtmpl": name + ".%(ext)s",
        "quiet": True,
        "overwrites": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)


def format_time(seconds):
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def transcribe(audio_file):
    model = WhisperModel("base", compute_type="int8")
    segments, info = model.transcribe(audio_file)
    results = []
    for seg in segments:
        results.append((seg.start, seg.text.strip()))
    return results


def find_changes(results):
    changes = []
    for start, text in results:
        lower = text.lower()
        if any(word in lower for word in TRIGGERS):
            changes.append((start, text))
    return changes


if __name__ == "__main__":
    url = sys.argv[1]
    print("Downloading audio...")
    audio = download_audio(url)
    print("Transcribing...")
    results = transcribe(audio)

    lines = ["FULL TRANSCRIPT", "---------------"]
    for start, text in results:
        lines.append(f"[{format_time(start)}] {text}")

    lines += ["", "CHANGE REQUESTS", "---------------"]
    changes = find_changes(results)
    if changes:
        for start, text in changes:
            lines.append(f"[{format_time(start)}] {text}")
    else:
        lines.append("No change requests found.")

    output = "\n".join(lines)
    print(output)

    with open("notes.txt", "w", encoding="utf-8") as f:
        f.write(output)
    print("\nSaved to notes.txt")