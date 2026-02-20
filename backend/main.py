from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO
import numpy as np
import cv2
import base64
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# -------------------------
# Cargar modelo
# -------------------------
model_path = os.path.join(os.path.dirname(__file__), "weights/best.pt")
model = YOLO(model_path)

# -------------------------
# Request schema
# -------------------------
class ImageRequest(BaseModel):
    image: str

# -------------------------
# Endpoint predict (PRIMERO)
# -------------------------
@app.post("/predict")
async def predict(request: ImageRequest):
    img_data = base64.b64decode(request.image)
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    img_resized = cv2.resize(img, (640, 480))

    results = model(img_resized, conf=0.25)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        detections.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "label": label,
            "confidence": conf
        })

    return {"detections": detections}


# -------------------------
# Montar frontend DESPUÉS
# -------------------------
frontend_path = os.path.join(os.path.dirname(__file__), "../frontend")
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
