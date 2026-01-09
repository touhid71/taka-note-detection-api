from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import io

from model import run_inference  # model.py to inference function import 

app = FastAPI(title="Bangladeshi Taka Detection API")

@app.get("/")
def home():
    return {"message": "Bangladeshi Taka Detection API is running."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    POST image file, get detections as JSON
    """
    try:
        # Image open
        image = Image.open(io.BytesIO(await file.read()))

        # Run YOLO inference
        results = run_inference(image)

        return JSONResponse(content={"predictions": results})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
