
import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from faster_whisper import WhisperModel

app = FastAPI(title="DubLintas Studio Backend")

model = None

def get_model():
    global model
    if model is None:
        model = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8"
        )
    return model

def to_srt_time(seconds):
    ms = int(seconds * 1000)
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    ms = ms % 1000
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

@app.get("/")
def home():
    return {"app": "DubLintas Studio", "status": "online"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/transcribe")
async def transcribe(video: UploadFile = File(...)):
    suffix = os.path.splitext(video.filename or "video.mp4")[1]
    path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix
        ) as temp:
            path = temp.name
            while chunk := await video.read(1024 * 1024):
                temp.write(chunk)

        whisper = get_model()
        segments, info = whisper.transcribe(
            path,
            beam_size=1
        )

        results = []
        srt = []

        for i, segment in enumerate(segments, start=1):
            text = segment.text.strip()
            results.append({
                "start": segment.start,
                "end": segment.end,
                "text": text
            })
            srt.append(
                f"{i}\n"
                f"{to_srt_time(segment.start)} --> "
                f"{to_srt_time(segment.end)}\n"
                f"{text}\n"
            )

        return {
            "language": info.language,
            "segments": results,
            "srt": "\n".join(srt)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if path and os.path.exists(path):
            os.remove(path)
          
