import time
import queue
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from transcribe import TRIGGERS, format_time

SAMPLE_RATE = 16000
CHUNK_SECONDS = 6

audio_queue = queue.Queue()


def callback(indata, frames, time_info, status):
    audio_queue.put(indata.copy())


def is_change(text):
    lower = text.lower()
    return any(word in lower for word in TRIGGERS)


def main():
    print("Loading model...")
    model = WhisperModel("base", compute_type="int8")
    print("Listening... Speak now. Press Ctrl+C to stop.\n")

    buffer = []
    collected = 0
    samples_done = 0
    all_lines = []
    change_lines = []

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", callback=callback):
            while True:
                data = audio_queue.get()
                buffer.append(data)
                collected += len(data)

                if collected >= SAMPLE_RATE * CHUNK_SECONDS:
                    audio = np.concatenate(buffer).flatten()
                    offset = samples_done / SAMPLE_RATE
                    samples_done += len(audio)
                    buffer = []
                    collected = 0

                    segments, _ = model.transcribe(audio, vad_filter=True)
                    for seg in segments:
                        text = seg.text.strip()
                        if not text:
                            continue
                        stamp = format_time(offset + seg.start)
                        line = f"[{stamp}] {text}"
                        all_lines.append(line)
                        if is_change(text):
                            change_lines.append(line)
                            print(">>> CHANGE " + line)
                        else:
                            print(line)
    except KeyboardInterrupt:
        print("\nStopped.")

    output = ["FULL TRANSCRIPT", "---------------"] + all_lines
    output += ["", "CHANGE REQUESTS", "---------------"]
    output += change_lines if change_lines else ["No change requests found."]

    with open("live_notes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    print("Saved to live_notes.txt")


if __name__ == "__main__":
    main()