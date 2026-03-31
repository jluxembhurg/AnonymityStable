import requests
import os

# Bingsu/YOLOv8n-face-onnx is a known reliable source for face landmarks
url = "https://huggingface.co/Bingsu/YOLOv8n-face-onnx/resolve/main/yolov8n-face.onnx"
dest = "models/yolov8n-face.onnx"

os.makedirs("models", exist_ok=True)

try:
    print(f"Downloading from Bingsu HF: {url}...")
    response = requests.get(url, stream=True, timeout=120, allow_redirects=True)
    response.raise_for_status()
    with open(dest, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Downloaded to {dest}")
    print(f"File size: {os.path.getsize(dest)} bytes")
except Exception as e:
    print(f"Error: {e}")
