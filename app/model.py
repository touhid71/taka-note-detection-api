from ultralytics import YOLO
import os

# Define the correct path inside the Docker container
MODEL_PATH = "/app/weights/best.pt"

# Attempt to load the model
try:
    model = YOLO(MODEL_PATH)
    # Print the classes the model is trained to detect
    print(f"DEBUG: Model loaded successfully!")
    print(f"DEBUG: Model Classes (The notes it can detect): {model.names}")
except Exception as e:
    print(f"DEBUG: Error loading model: {e}")

def run_inference(image):
    # Lowering confidence threshold to ensure detections are captured
    results = model(image, conf=0.01) 
    detections = []

    for r in results:
        # Display the number of boxes detected in the terminal
        print(f"DEBUG: Processing image... Boxes found: {len(r.boxes)}")
        
        for box in r.boxes:
            detections.append({
                "class": model.names[int(box.cls)],
                "confidence": round(float(box.conf), 2),
                "bbox": box.xyxy[0].tolist()
            })

    return detections