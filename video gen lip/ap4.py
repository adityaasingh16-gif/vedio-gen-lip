
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import whisper
from moviepy.editor import VideoFileClip, AudioFileClip
from gtts import gTTS
from deep_translator import GoogleTranslator

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Load Whisper model
model = whisper.load_model("base")

@app.post("/dub-video/")
async def dub_video(file: UploadFile = File(...), target_lang: str = Form(...)):

    # Save uploaded video
    video_path = os.path.join(UPLOAD_FOLDER, file.filename)
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract audio
    video = VideoFileClip(video_path)
    audio_path = os.path.join(UPLOAD_FOLDER, "audio.wav")
    video.audio.write_audiofile(audio_path)

    # Speech to Text
    result = model.transcribe(audio_path)
    original_text = result["text"]

    # Translate
    translated_text = GoogleTranslator(source='auto', target=target_lang).translate(original_text)

    # Text to Speech
    tts = gTTS(translated_text, lang=target_lang)
    dubbed_audio_path = os.path.join(PROCESSED_FOLDER, "dubbed_audio.mp3")
    tts.save(dubbed_audio_path)

    # Replace Audio
    new_audio = AudioFileClip(dubbed_audio_path)
    final_video = video.set_audio(new_audio)

    output_video_path = os.path.join(PROCESSED_FOLDER, "final_video.mp4")
    final_video.write_videofile(output_video_path, codec="libx264")

    return FileResponse(output_video_path, media_type="video/mp4", filename="dubbed_video.mp4")