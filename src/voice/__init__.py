from contextlib import asynccontextmanager
from typing import Annotated, List, TypedDict
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from moonshine_voice import (
    Transcriber,
    load_wav_file,
    get_model_for_language,
    TextToSpeech,
    list_tts_voices
)
import os
import wave
import struct
import time
import tempfile
import logging
import threading

logger = logging.getLogger(__name__)

DEFAULT_TTS_VOICE = "zipvoice_new_zealand_female"


class TTSVoiceCatalog(TypedDict):
    present: list[str]
    downloadable: list[str]


# Get project root directory
project_root = os.path.dirname(os.path.abspath(__file__))
project_dir = project_root[:-9]


# Model objects are not assumed to be thread-safe. Inference runs in worker
# threads so the event loop stays free, but calls on each model are serialised.
transcriber_lock = threading.Lock()
tts_lock = threading.Lock()


def transcribe(transcriber: Transcriber, audio_data: List[float], sample_rate: int):
    transcript = transcriber.transcribe_without_streaming(audio_data, sample_rate=sample_rate, flags=0)
    return transcript

def load_models():
    model_path, model_arch = get_model_for_language("en")
    transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
    tts = TextToSpeech().language("en")
    tts.voice(DEFAULT_TTS_VOICE)
    tts.load()
    return transcriber, tts


def unload_models(app: FastAPI):
    for name in ("transcriber", "tts"):
        component = getattr(app.state, name, None)
        close = getattr(component, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.exception("Failed to close %s", name)
        setattr(app.state, name, None)
    app.state.tts_voice = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.transcriber = None
    app.state.tts = None
    app.state.tts_voice = None
    app.state.startup_error = None
    try:
        app.state.transcriber, app.state.tts = load_models()
        app.state.tts_voice = DEFAULT_TTS_VOICE
    except Exception as error:
        logger.exception("Speech model initialization failed")
        app.state.startup_error = f"{type(error).__name__}: {error}"
        unload_models(app)
        raise
    try:
        yield
    finally:
        unload_models(app)


app = FastAPI(title="SimpleVoice", lifespan=lifespan)


def is_ready(app: FastAPI) -> bool:
    return (
        getattr(app.state, "transcriber", None) is not None
        and getattr(app.state, "tts", None) is not None
    )


def require_ready(request: Request):
    if not is_ready(request.app):
        raise HTTPException(status_code=503, detail="Speech models are not ready")
    return request.app.state


@app.get("/ping")
def read_root():
    return "online"


@app.get("/ready")
def read_ready(request: Request):
    require_ready(request)
    return "ready"


@app.get("/voices")
def read_voices() -> TTSVoiceCatalog:
    return list_tts_voices("en")


@app.post("/speech")
async def convert_speech_to_text(file: UploadFile, request: Request):
    state = require_ready(request)
    if file.content_type != "audio/wav":
        return {"error": "Invalid file type. Please upload a WAV file."}
    else:
        if not os.path.isdir("tmp"):
            os.makedirs("tmp")

        # Save the uploaded file to a temporary location
        temp_file_path = f"tmp/{file.filename}"
        with open(temp_file_path, "wb") as temp_file:
            temp_file.write(await file.read())
        
        try:
            generated_text = await run_in_threadpool(
                transcribe_file, state.transcriber, temp_file_path
            )
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)  # Clean up the temporary file

        return {"generated_text": generated_text}


def transcribe_file(transcriber: Transcriber, path: str) -> str:
    audio_data, sample_rate = load_wav_file(path)
    with transcriber_lock:
        transcript = transcribe(transcriber, audio_data, sample_rate=sample_rate)
    return "".join(line.text + " " for line in transcript.lines)

def save_tuple_to_wav(audio_tuple, output_filename):
    """
    Converts a tuple containing (float_samples_list, sample_rate) into a 16-bit WAV file.
    
    :param audio_tuple: A tuple structured as (list_of_floats, int_sample_rate)
    :param output_filename: Path to the target .wav file
    """
    # 1. Unpack the tuple directly
    float_samples, sample_rate = audio_tuple
    
    int_samples = []
    
    # 2. Scale and clip float samples (-1.0 to 1.0) into 16-bit integers
    for sample in float_samples:
        scaled = int(sample * 32767.0)
        clipped = max(-32768, min(32767, scaled))  # Prevent audio clipping overflow
        int_samples.append(clipped)
        
    # 3. Write to WAV
    with wave.open(output_filename, 'wb') as wav_file:
        n_channels = 1       # 1 for Mono, 2 for Stereo
        sample_width = 2     # 2 bytes = 16-bit audio
        num_frames = len(int_samples)
        
        wav_file.setparams((n_channels, sample_width, sample_rate, num_frames, 'NONE', 'not compressed'))
        
        # Pack as signed 16-bit shorts ('h')
        packed_data = struct.pack(f"{num_frames}h", *int_samples)
        wav_file.writeframes(packed_data)

def synthesize(state, text: str, voice: str | None = None):
    with tts_lock:
        requested_voice = voice or DEFAULT_TTS_VOICE
        if state.tts_voice != requested_voice:
            state.tts_voice = None
            state.tts.close()
            state.tts.voice(requested_voice)
            state.tts.load()
            state.tts_voice = requested_voice
        return state.tts.synthesize(text)


@app.post("/text")
async def convert_text_to_speech(
    text: str,
    request: Request,
    voice: Annotated[
        str | None,
        Query(description="Supported English voice ID from GET /voices."),
    ] = None,
):
    state = require_ready(request)
    if voice is not None:
        supported_voices = list_tts_voices("en")
        supported_voice_ids = set(supported_voices["present"]) | set(
            supported_voices["downloadable"]
        )
        if voice not in supported_voice_ids:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported voice '{voice}'. See GET /voices for supported voice IDs.",
            )
    pcm_data = await run_in_threadpool(synthesize, state, text, voice)
    # Save the generated speech to a temporary WAV file
    timestamp = int(time.time())
    filename = f"generated_speech_{timestamp}.wav"
    if not os.path.isdir("tmp"):
        os.makedirs("tmp")    

    with tempfile.NamedTemporaryFile(suffix=".wav", dir="tmp", delete=False) as temp_file:
        temp_file_path = temp_file.name
    try:
        save_tuple_to_wav(pcm_data, temp_file_path)
    except Exception:
        os.remove(temp_file_path)
        raise

    return FileResponse(
        temp_file_path, media_type="audio/wav", filename=filename,
        background=BackgroundTask(os.remove, temp_file_path),
    )

def main() -> None:
    print("Hello from voice!")