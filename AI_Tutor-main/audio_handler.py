import io

import google.generativeai as genai

from config import GOOGLE_API_KEY, gTTS


def detect_audio_mime_type(voice_payload):
    fmt = str(voice_payload.get("format", "")).lower()
    if "wav" in fmt:
        return "audio/wav"
    if "mp3" in fmt or "mpeg" in fmt:
        return "audio/mpeg"
    if "ogg" in fmt or "opus" in fmt:
        return "audio/ogg"
    if "webm" in fmt:
        return "audio/webm"

    audio_bytes = voice_payload.get("bytes", b"")
    if isinstance(audio_bytes, (bytes, bytearray)):
        if audio_bytes.startswith(b"RIFF"):
            return "audio/wav"
        if audio_bytes.startswith(b"ID3"):
            return "audio/mpeg"
        if audio_bytes.startswith(b"OggS"):
            return "audio/ogg"

    return "audio/webm"


def transcribe_audio_payload(voice_payload):
    if not GOOGLE_API_KEY:
        return "⚠️ Voice input needs GOOGLE_API_KEY in your .env file."

    audio_bytes = voice_payload.get("bytes") if isinstance(voice_payload, dict) else None
    if not audio_bytes:
        return "⚠️ No audio was captured."

    mime_candidates = [detect_audio_mime_type(voice_payload), "audio/webm", "audio/ogg", "audio/wav"]
    seen = set()
    unique_mimes = []
    for mime in mime_candidates:
        if mime not in seen:
            seen.add(mime)
            unique_mimes.append(mime)

    prompt = (
        "Transcribe this user audio. Return only the transcript text with no labels, "
        "no quotes, and no explanation. If speech is not intelligible, return an empty string."
    )

    model = genai.GenerativeModel("gemini-2.5-flash")
    last_error = None
    for mime_type in unique_mimes:
        try:
            response = model.generate_content(
                [
                    prompt,
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": audio_bytes,
                        }
                    },
                ]
            )
            transcript = (response.text or "").strip()
            if transcript.lower() in {"", "silence", "[silence]", "(silence)"}:
                return ""
            return transcript
        except Exception as e:
            last_error = e

    return f"⚠️ Could not transcribe audio with Gemini: {last_error}"


def synthesize_speech_bytes(text, lang="en"):
    if gTTS is None:
        return None

    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        return None

    try:
        audio_buffer = io.BytesIO()
        tts = gTTS(text=cleaned_text, lang=lang)
        tts.write_to_fp(audio_buffer)
        return audio_buffer.getvalue()
    except Exception:
        return None
