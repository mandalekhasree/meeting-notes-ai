# Meeting Notes AI

Turns meetings into timestamped transcripts and automatically detects
client change requests, in many languages.

## Features
- Transcribe YouTube videos
- Upload audio or video files
- Live meeting transcription from the microphone
- Language selector (Telugu, Hindi, Tamil, English and more) with auto-detect
- Optional "Translate to English" so all notes come out in English
- AI detects client change requests and writes short English summaries
- Download notes as a text file or PDF

## How it works
- English audio and live English speech: Whisper runs locally (faster-whisper)
- Other languages: audio is transcribed by the Gemini API
- Change requests: Gemini reads the transcript and flags requests
- If there is no API key, or Gemini fails, the app falls back to Whisper
  and keyword-based detection

## Tech stack
Python, FastAPI, faster-whisper, yt-dlp, FFmpeg, HTML/JavaScript,
Google Gemini API

## Requirements
- Python 3.11
- FFmpeg installed and available on PATH
- Internet connection (the first run downloads the Whisper model)

## How to run (Windows)
1. git clone https://github.com/mandalekhasree/meeting-notes-ai.git
2. cd meeting-notes-ai
3. python -m venv venv
4. venv\Scripts\activate
5. pip install -r requirements.txt
6. Copy .env.example to .env and add your key (see below)
7. uvicorn main:app
8. Open http://127.0.0.1:8000

## AI setup
Create a file named .env (copy .env.example) with this line:

GEMINI_API_KEY=your_key_here

Get a free key from Google AI Studio. Never share your key or upload
the .env file. Without a key, the app uses Whisper and keyword detection.

## Notes
- Audio sent to Gemini leaves your computer, so use sample or public
  content, not confidential meetings.
- The free tier has usage limits. Very long videos may fall back to Whisper.
- In live mode, pause briefly after each sentence for best results.

## Project files
- main.py: web server (FastAPI) with the upload, YouTube and live endpoints
- transcribe.py: downloads YouTube audio and basic transcription helpers
- ai.py: Gemini calls for transcription and change-request detection
- index.html: the web page
- live.py: simple command-line microphone version
- test_api.py: checks that the Gemini key works