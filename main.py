"""
from fastapi import FastAPI, UploadFile, File
from app.services.speech_to_text.speech_to_text import SpeechToText
from app.services.text_to_llm.text_to_llm import TextToLLM

app = FastAPI(title="AI Assistant")

# Instantiate SpeechToText class
speech_to_text = SpeechToText()

@app.get("/")
async def root():
    return {"message": "Welcome to the AI Assistant API!"}

# # Define route for speech-to-text
# @app.post("/speech-to-text")
# async def speech_to_text_endpoint(audio: UploadFile = File(...)):
#     return await speech_to_text.transcribe_audio(audio)


@app.post("/llm-to-text")
async def text_to_llm_endpoint(audio: UploadFile = File(...)):
    try:
        text_to_llm = TextToLLM()
        prompt = await speech_to_text.transcribe_audio(audio)
        # print(prompt["transcription"])
        prompt = prompt["transcription"]
        if not prompt:
            return {"error": "No transcription available from audio."}
        response = await text_to_llm.generate_response(prompt)
        return {"response": response}
    except ValueError as e:
        return {"error": str(e)}
    




if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
    
"""


from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from app.services.speech_to_text.speech_to_text import SpeechToText
from app.services.text_to_llm.text_to_llm import TextToLLM
from app.services.text_to_speech.text_to_speech import TextToSpeech

app = FastAPI(title="AI Assistant")

# Instantiate classes
speech_to_text = SpeechToText()
text_to_llm = TextToLLM()
text_to_speech = TextToSpeech()

@app.get("/")
async def root():
    return {"message": "Welcome to the AI Assistant API!"}

# Define route for speech-to-text
@app.post("/speech-to-text")
async def speech_to_text_endpoint(audio: UploadFile = File(...)):
    return await speech_to_text.transcribe_audio(audio)

@app.post("/text-to-llm")
async def text_to_llm_endpoint(audio: UploadFile = File(...)):
    try:
        prompt = await speech_to_text.transcribe_audio(audio)
        prompt = prompt["transcription"]
        if not prompt:
            return {"error": "No transcription available from audio."}
        response = await text_to_llm.generate_response(prompt)
        return {"response": response}
    except ValueError as e:
        return {"error": str(e)}

@app.post("/voice-to-voice")
async def voice_to_voice_endpoint(audio: UploadFile = File(...)):
    try:
        # Step 1: Transcribe audio to text
        prompt = await speech_to_text.transcribe_audio(audio)
        prompt = prompt["transcription"]
        if not prompt:
            return {"error": "No transcription available from audio."}
        
        # Step 2: Generate LLM response (using LangChain)
        llm_response = await text_to_llm.generate_response(prompt)
        
        # Step 3: Convert LLM response to speech
        audio_buffer = await text_to_speech.generate_speech(llm_response)
        
        # Return the audio as a streaming response
        return StreamingResponse(
            audio_buffer,
            media_type="audio/mp3",
            headers={"Content-Disposition": "attachment; filename=voice_response.mp3"}
        )
    except ValueError as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)