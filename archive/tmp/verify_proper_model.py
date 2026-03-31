import cv2
import numpy as np
import onnxruntime as ort
from detector import FaceDetector

def test_model():
    print("---[ VERIFYING PROPER MODEL ]---")
    try:
        detector = FaceDetector("models/face_yolov8n.onnx")
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # Create dummy black frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Add a white square in the center as a "blob" (won't look like a face, but tests execution)
    frame[300:400, 590:690] = 255
    
    try:
        res = detector.detect_faces(frame)
        print(f"✅ Detection function executed. Found {len(res)} detections on dummy frame.")
        if len(res) > 0:
            print(f"Sample Confidence: {res[0]['confidence']}")
            print(f"Landmarks Shape: {res[0]['keypoints'].shape}")
            
    except Exception as e:
        print(f"❌ Failed during detection: {e}")

if __name__ == "__main__":
    test_model()
