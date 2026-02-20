from ultralytics import YOLO
import cv2

# Carga el modelo best YOLO
model = YOLO("weights/best.pt")

# Se carga un video como entrada
#video_path = "./Videos/sampleVideo.mp4"

# Usa la webcam como entrada
cap = cv2.VideoCapture(0)

while cap.isOpened():
    # Lee el frame del video
    ret, frame = cap.read()
    if not ret:
        break

    # Realiza la inferencia de YOLO sobre el frame
    results = model(frame)

    # Extrae y visualiza los resultados
    annotated_frame = results[0].plot()
    #print(annotated_frame)

    cv2.imshow("YOLO Inference", annotated_frame)

    # El ciclo se rompe al presionar "Esc"
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()