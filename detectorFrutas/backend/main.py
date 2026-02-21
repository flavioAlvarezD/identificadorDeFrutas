from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import base64

app = FastAPI()

# Permitir acceso desde cualquier origen
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar el modelo YOLO
model = YOLO("weights/best.pt")

# Servir la página web automáticamente
@app.get("/")
async def get():
    html_content = """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>YOLO Webcam Detection</title>
        <style>
            body { margin: 0; overflow: hidden; font-family: Arial; background: #111;}
            #canvas { display: block; margin: auto; }
            #watermark {
                position: absolute;
                bottom: 10px;
                right: 10px;
                color: white;
                font-size: 14px;
                background: rgba(0,0,0,0.3);
                padding: 4px 8px;
                border-radius: 4px;
                z-index: 999;
            }
        </style>
    </head>
    <body>
        <video id="video" autoplay playsinline style="display:none;"></video>
        <canvas id="canvas"></canvas>
        <div id="watermark">Developed by Flavio Alvarez</div>
        <script>
            const ws = new WebSocket("ws://" + location.hostname + ":8000/ws");
            const video = document.getElementById("video");
            const canvas = document.getElementById("canvas");
            const ctx = canvas.getContext("2d");

            navigator.mediaDevices.getUserMedia({video:true}).then(stream => {
                video.srcObject = stream;
            });

            function sendFrame(){
                if(video.readyState === video.HAVE_ENOUGH_DATA){
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

                    canvas.toBlob(async blob => {
                        const arrayBuffer = await blob.arrayBuffer();
                        const base64Frame = btoa(String.fromCharCode(...new Uint8Array(arrayBuffer)));
                        ws.send(base64Frame);
                    }, 'image/jpeg');
                }
                requestAnimationFrame(sendFrame);
            }

            ws.onmessage = (event) => {
                const img = new Image();
                img.src = 'data:image/jpeg;base64,' + event.data;
                img.onload = () => ctx.drawImage(img,0,0,canvas.width,canvas.height);
            };

            video.onplay = () => requestAnimationFrame(sendFrame);
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

# WebSocket para streaming de frames
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    while True:
        try:
            # Recibir frame en base64
            data = await websocket.receive_text()
            img_bytes = base64.b64decode(data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            # Inferencia YOLO
            results = model(frame)
            annotated = results[0].plot()

            # Convertir a JPEG y enviar
            _, buffer = cv2.imencode('.jpg', annotated)
            await websocket.send_text(base64.b64encode(buffer).decode())
        except Exception as e:
            print("Error:", e)
            break
