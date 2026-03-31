import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Dict

class FaceDetector:
    """
    Wrapper for YOLOv8-face detection with 5-point facial landmarks.
    Fully vectorized NumPy implementation for real-time CPU performance.
    """
    
    def __init__(self, model_path: str = "models/face_yolov8n.onnx"):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        
        self.buffer_pct = 0.15
        self.conf_threshold = 0.5
        self.iou_threshold = 0.45

    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detects faces and returns boxes/landmarks with high-speed vectorization.
        """
        h, w = frame.shape[:2]
        
        blob = cv2.resize(frame, (640, 640))
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32) / 255.0
        
        outputs = self.session.run(None, {self.input_name: blob})
        output = outputs[0][0] # Expected shape: (15, 8400)
        
        # Robust shape check: If the output is transposed (8400, 15), fix it automatically
        if output.shape[0] > output.shape[1] and output.shape[1] == 15:
            output = output.T
        
        if output.shape[0] != 15:
            # Fallback for models without landmarks (5-channel)
            if not hasattr(self, '_warned_shape'):
                print(f"[WARN] Detector model has shape {output.shape}. Landmarks (stability/pose) will be disabled.")
                self._warned_shape = True
            
            # If it's a 5-channel model, we can still return boxes
            if output.shape[0] == 5:
                scores = output[4, :]
                mask = scores > self.conf_threshold
                if not np.any(mask): return []
                filtered_output = output[:, mask]
                confidences = scores[mask].tolist()
                cx, cy, bw, bh = filtered_output[0:4, :]
                sx, sy = w / 640.0, h / 640.0
                x1 = (cx - bw/2) * sx
                y1 = (cy - bh/2) * sy
                x2 = (cx + bw/2) * sx
                y2 = (cy + bh/2) * sy
                boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.int32).tolist()
                indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.iou_threshold)
                if len(indices) == 0: return []
                results = []
                idx_list = indices.flatten() if isinstance(indices, np.ndarray) else indices
                for idx in idx_list:
                    results.append({
                        "box": boxes[idx],
                        "keypoints": np.zeros((5, 2)), # Placeholder
                        "confidence": confidences[idx]
                    })
                return results
            return []
        
        scores = output[4, :]
        mask = scores > self.conf_threshold
        if not np.any(mask):
            return []
            
        filtered_output = output[:, mask]
        confidences = scores[mask].tolist()
        
        cx, cy, bw, bh = filtered_output[0:4, :]
        sx, sy = w / 640.0, h / 640.0
        
        x1 = (cx - bw/2) * sx
        y1 = (cy - bh/2) * sy
        x2 = (cx + bw/2) * sx
        y2 = (cy + bh/2) * sy
        
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.int32).tolist()
        kps_raw = filtered_output[5:15, :].T.reshape(-1, 5, 2)
        kps_raw[..., 0] *= sx
        kps_raw[..., 1] *= sy
        
        # NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.iou_threshold)
        
        if len(indices) == 0:
            return []
            
        results = []
        # Support different OpenCV versions for NMS output format
        filtered_indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
        
        for idx in filtered_indices:
            bx1, by1, bx2, by2 = boxes[idx]
            
            bw_box, bh_box = bx2 - bx1, by2 - by1
            dx, dy = int(bw_box * self.buffer_pct), int(bh_box * self.buffer_pct)
            nb = (max(0, bx1-dx), max(0, by1-dy), min(w, bx2+dx), min(h, by2+dy))
            
            results.append({
                "box": nb,
                "keypoints": kps_raw[idx],
                "confidence": confidences[idx]
            })
            
        return results

    def get_face_center(self, result: Dict) -> Tuple[int, int]:
        """
        Calculates the central coordinate of the face.
        Uses landmarks if available, otherwise falls back to bounding box center.
        """
        kps = result["keypoints"]
        # If landmarks are [0,0] (fallback mode), use the bounding box center
        if np.all(kps == 0):
            x1, y1, x2, y2 = result['box']
            return int((x1 + x2) / 2), int((y1 + y2) / 2)

        # Stable landmark-based center
        eye_mid = (kps[0] + kps[1]) / 2
        mouth_mid = (kps[3] + kps[4]) / 2
        center = (eye_mid + mouth_mid) / 2
        return int(center[0]), int(center[1])
