import requests
import onnxruntime as ort
import os

# Set of potential URLs for the landmark-capable YOLOv8-face model
# 1. Official Bingsu adetailer (Face YOLOv8n)
# 2. Yakhyo's github repo
# 3. Known Hugging Face resolve
urls = [
    "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.onnx",
    "https://github.com/yakhyo/yolov8-face/raw/main/model/yolov8n-face.onnx",
    "https://huggingface.co/Bingsu/YOLOv8n-face-onnx/resolve/main/yolov8n-face.onnx"
]

dest = "models/yolov8n-face.onnx"
os.makedirs("models", exist_ok=True)

success = False
for url in urls:
    print(f"Trying to download landmark model from: {url}")
    try:
        r = requests.get(url, stream=True, timeout=30, allow_redirects=True)
        if r.status_code == 200:
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Verify shape
            session = ort.InferenceSession(dest)
            output_shape = session.get_outputs()[0].shape
            print(f"Verified Shape: {output_shape}")
            if output_shape[1] >= 15:
                print(f"[SUCCESS] Landmark model restored from {url}")
                success = True
                break
            else:
                print(f"[WARNING] Model from {url} has only {output_shape[1]} outputs (Missing landmarks). Skipping.")
        else:
            print(f"[ERROR] HTTP {r.status_code} for {url}")
    except Exception as e:
        print(f"[ERROR] Connection failed for {url}: {e}")

if not success:
    print("\n[CRITICAL] Could not find a landmark-capable model online.")
    print("Enrollment requires a YOLOv8 model with 15 output columns (Box, Conf, 5 Landmarks).")
