import os
from dotenv import load_dotenv
from fastapi import UploadFile, File, HTTPException
from groq import Groq
from langchain_groq import ChatGroq

class SpeechToText:
    def __init__(self):
        # Load environment variables
        load_dotenv()
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        
        # Initialize Groq client for Whisper transcription
        self.groq_client = Groq(api_key=self.groq_api_key)

        # Initialize LangChain Groq LLM (for potential future use)
        self.llm = ChatGroq(
            model="llama3-8b-8192",
            api_key=self.groq_api_key,
            temperature=0.7,
        )

    async def transcribe_audio(self, audio: UploadFile = File(...)) -> dict:
        """
        Transcribe audio file to text using Groq's Whisper model.
        Accepts audio file and returns transcribed text.
        Supported audio formats: mp3, wav, etc. (as per Groq Whisper).
        """
        try:
            # Read audio file
            audio_content = await audio.read()
            audio_filename = audio.filename

            # Transcribe audio using Groq's Whisper
            transcription = self.groq_client.audio.transcriptions.create(
                file=(audio_filename, audio_content),
                model="distil-whisper-large-v3-en",
                response_format="text"
            )
            # Since response_format="text", transcription is a string, not an object
            transcribed_text = transcription.strip()

            if not transcribed_text:
                raise ValueError("No text transcribed from audio.")

            return {"transcription": transcribed_text}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))