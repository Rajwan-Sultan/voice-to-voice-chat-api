import io
from gtts import gTTS

class TextToSpeech:
    def __init__(self):
        pass  # No API key needed for gTTS; it's offline-capable

    async def generate_speech(self, text: str) -> io.BytesIO:
        """
        Convert text to speech using gTTS and return the audio as a BytesIO buffer.
        """
        try:
            # Generate speech
            tts = gTTS(text=text, lang="en")  # English language; can change if needed
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            return audio_buffer
        except Exception as e:
            raise ValueError(f"Error generating speech: {str(e)}")