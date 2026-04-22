import cv2
import numpy as np
import os
import time
from detector import FaceDetector
from recognizer import FaceRecognizer

class EnrollmentModule:
    def __init__(self, detector=None, recognizer=None):
        self.detector = detector if detector else FaceDetector()
        self.recognizer = recognizer if recognizer else FaceRecognizer()
        self.save_path = "data/vlogger_profiles.npy"
        
        # 5 Key Angles: Front, Left Profile, Right Profile, Up, Down
        self.zones = ["Front", "Left", "Right", "Up", "Down"]
        self.coverage = {z: 0 for z in self.zones}
        
        # Pro Target: 1 "Master" embedding per direction
        self.samples_per_direction = 10 # Faster capture (~1.5 seconds)
        self.current_buffer = [] 
        
        self.frame_count = 0
        self.embeddings = []
        
        self.instr_map = {
            "Front": "Look Center", 
            "Left": "Turn Head LEFT", 
            "Right": "Turn Head RIGHT",
            "Up": "Look UP", 
            "Down": "Look DOWN"
        }
        
        # Stability State
        self.last_offset_x = 50.0
        self.last_offset_y = 50.0
        self.missed_frames = 0
        self.max_missed = 15 # Grace period for missed detections
        self.wrong_pose_frames = 0
        self.max_wrong_pose = 10 # Grace period for looking slightly away
        
        # Stability History
        self.center_history = []
        self.max_history = 5

    def reset(self):
        """Resets the enrollment status and buffers."""
        self.coverage = {z: 0 for z in self.zones}
        self.current_buffer = []
        self.embeddings = []
        self.last_offset_x = 50.0
        self.last_offset_y = 50.0
        self.missed_frames = 0
        print("[ENROLL] Enrollment State Reset.")

    def get_pose(self, frame, results=None) -> tuple[str | None, float, float]:
        """
        Uses YOLOv8 5-point landmarks for robust pose estimation.
        Landmarks: 0:L_Eye, 1:R_Eye, 2:Nose, 3:L_Mouth, 4:R_Mouth
        """
        if results is None:
            results = self.detector.detect_faces(frame)
            
        if not results:
            return None, self.last_offset_x, self.last_offset_y
            
        # Focus on the highest confidence face for enrollment
        results.sort(key=lambda x: x['confidence'], reverse=True)
        face = results[0]
        kps = face['keypoints'] # 5x2 array
        
        # Check if landmarks are zeroed (Fallback for 5-channel models)
        if np.all(kps == 0):
            return self.get_pose_from_box(frame, face)
        
        # 1. Yaw (Horizontal Rotation)
        # Ratio of nose horizontal position between two eyes
        # 0.5 is centered. > 0.7 is Left, < 0.3 is Right
        eye_dist = np.linalg.norm(kps[0] - kps[1])
        if eye_dist == 0: return None, 50, 50
        
        # Project nose onto the eye line
        eye_vec = kps[1] - kps[0]
        nose_vec = kps[2] - kps[0]
        proj = np.dot(nose_vec, eye_vec) / (np.linalg.norm(eye_vec)**2)
        yaw_score = proj # 0.5 is center
        
        # 2. Pitch (Vertical Tilt)
        # Position of nose relative to eye-mouth vertical midpoint
        eye_mid = (kps[0] + kps[1]) / 2
        mouth_mid = (kps[3] + kps[4]) / 2
        face_height = np.linalg.norm(mouth_mid - eye_mid)
        if face_height == 0: return None, 50, 50
        
        nose_vertical_pos = np.linalg.norm(kps[2] - eye_mid) / face_height
        pitch_score = nose_vertical_pos # ~0.4-0.5 is center
        
        # Smoothing (EMA) - Increased alpha for faster response
        smoothed_x = (0.4 * yaw_score * 100) + (0.6 * self.last_offset_x)
        smoothed_y = (0.4 * pitch_score * 100) + (0.6 * self.last_offset_y)
        self.last_offset_x = smoothed_x
        self.last_offset_y = smoothed_y
        
        # Triage Pose (Thresholds broadened for stability)
        current_pose = "Front"
        if smoothed_x > 68: current_pose = "Left"
        elif smoothed_x < 32: current_pose = "Right"
        elif smoothed_y < 38: current_pose = "Up"
        elif smoothed_y > 62: current_pose = "Down"
        else: current_pose = "Front"
        
        return current_pose, smoothed_x, smoothed_y

    def get_pose_from_box(self, frame: np.ndarray, face_result: dict) -> tuple[str | None, float, float]:
        """
        Fallback pose estimation using the face bounding box position.
        Yaw: Left/Right based on X position.
        Pitch: Up/Down based on Y position.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_result['box']
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        
        # Calculate scores relative to frame (0-1 range)
        # Yaw: 0.0 (Far Left) to 1.0 (Far Right). 0.5 is Center.
        yaw_score = cx / w
        # Pitch: 0.0 (Far Top) to 1.0 (Far Bottom). 0.5 is Center.
        pitch_score = cy / h
        
        # Normalize to the same scale as landmark-based scores
        # Landmark yaw was approx 0.5 centered.
        # Box yaw 0.5 is also centered.
        # Increase smoothing speed for better responsiveness (0.6 alpha)
        smoothed_x = (0.6 * yaw_score * 100) + (0.4 * self.last_offset_x)
        smoothed_y = (0.6 * pitch_score * 100) + (0.4 * self.last_offset_y)
        self.last_offset_x = smoothed_x
        self.last_offset_y = smoothed_y
        
        # Thresholds centered around 50%
        current_pose = "Front"
        if smoothed_x < 48: current_pose = "Left"
        elif smoothed_x > 52: current_pose = "Right"
        elif smoothed_y < 47: current_pose = "Up"
        elif smoothed_y > 53: current_pose = "Down"
        else: current_pose = "Front"
        
        return current_pose, smoothed_x, smoothed_y

    def is_face_stable(self, face_result: dict, frame_shape: tuple) -> bool:
        """
        Heuristic to ensure the face is suitable for enrollment.
        Checks: Size, Centering, and landmark presence.
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = face_result['box']
        bw, bh = x2 - x1, y2 - y1
        
        # 1. Size Check (Face should be at least 20% of frame height)
        if bh < (h * 0.20): return False
        
        # 2. Centering Check (Face center should be within the middle 60% of frame)
        cx, cy = self.detector.get_face_center(face_result)
        if cx < (w * 0.2) or cx > (w * 0.8) or cy < (h * 0.2) or cy > (h * 0.8):
            return False
            
        # 3. Movement Stability (Center of face shouldn't jump too much)
        self.center_history.append((cx, cy))
        if len(self.center_history) > self.max_history:
            self.center_history.pop(0)
            
        if len(self.center_history) == self.max_history:
            coords = np.array(self.center_history)
            std_dev = np.std(coords, axis=0)
            if np.max(std_dev) > 30: # Relaxed from 15 for box-only mode
                return False
                
        return True

    def process_enrollment_frame(self, frame, detections=None):
        """High-Fidelity AI Enrollment Session"""
        current_pose, norm_x, norm_y = self.get_pose(frame, detections)
        
        # Find next target
        target_direction = None
        for z in self.zones:
            if self.coverage[z] < 100:
                target_direction = z
                break
        
        # Logic Loop
        if current_pose == target_direction:
            self.missed_frames = 0
            self.wrong_pose_frames = 0
            
            # Use pre-detected face for speed
            target_face = None
            if detections:
                detections.sort(key=lambda r: (r['box'][2]-r['box'][0]) * (r['box'][3]-r['box'][1]), reverse=True)
                target_face = detections[0]
            else:
                results = self.detector.detect_faces(frame)
                if results:
                    results.sort(key=lambda r: (r['box'][2]-r['box'][0]) * (r['box'][3]-r['box'][1]), reverse=True)
                    target_face = results[0]

            if target_face:
                if not self.is_face_stable(target_face, frame.shape):
                    return {
                        "current_zone": current_pose,
                        "target_zone": target_direction,
                        "next_instruction": "STABILIZE FACE IN CENTER",
                        "coverage": self.coverage,
                        "progress": sum(self.coverage.values()) / (len(self.zones) * 100),
                        "is_complete": False,
                        "norm_x": norm_x,
                        "norm_y": norm_y
                    }

                box = target_face['box']
                kps = target_face['keypoints']
                face_img = frame[box[1]:box[3], box[0]:box[2]]
                
                if face_img.size > 0:
                    # --- QUALITY CHECK: Sharpness Filter ---
                    gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                    sharpness = cv2.Laplacian(gray_face, cv2.CV_64F).var()
                    if sharpness < 100: # Threshold for "too blurry"
                        return {
                            "current_zone": current_pose,
                            "target_zone": target_direction,
                            "next_instruction": "HOLD STILL (BLURRY)",
                            "coverage": self.coverage,
                            "progress": sum(self.coverage.values()) / (len(self.zones) * 100),
                            "is_complete": False,
                            "norm_x": norm_x, "norm_y": norm_y
                        }

                    # --- SYNTHETIC LANDMARKS (For 5-channel models) ---
                    if np.all(kps == 0):
                        # Estimate eye/nose/mouth positions based on box proportions
                        # Standard face ratios: eyes at 35%, nose at 55%, mouth at 80%
                        fbw, fbh = face_img.shape[1], face_img.shape[0]
                        kps = np.array([
                            [fbw * 0.35, fbh * 0.35], # L Eye
                            [fbw * 0.65, fbh * 0.35], # R Eye
                            [fbw * 0.50, fbh * 0.55], # Nose
                            [fbw * 0.40, fbh * 0.80], # L Mouth
                            [fbw * 0.60, fbh * 0.80]  # R Mouth
                        ])
                    else:
                        # Localize real landmarks
                        kps = kps - [box[0], box[1]]

                    try:
                        # Use Alignment for high-fidelity enrollment
                        v_emb = self.recognizer.get_vlogger_embedding(face_img, kps)
                        s_emb = self.recognizer.get_spatial_embedding(face_img)
                        
                        self.current_buffer.append({"vlogger": v_emb, "spatial": s_emb})
                        self.coverage[target_direction] = int((len(self.current_buffer) / self.samples_per_direction) * 100)
                        
                        if len(self.current_buffer) >= self.samples_per_direction:
                            # Use median to filter out outliers
                            v_all = np.array([b["vlogger"] for b in self.current_buffer])
                            s_all = np.array([b["spatial"] for b in self.current_buffer])
                            avg_v = np.median(v_all, axis=0)
                            avg_s = np.median(s_all, axis=0)
                            
                            avg_v /= (np.linalg.norm(avg_v) + 1e-6)
                            avg_s /= (np.linalg.norm(avg_s) + 1e-6)
                            
                            self.embeddings.append({"vlogger": avg_v, "spatial": avg_s})
                            self.current_buffer = [] 
                            print(f"[ENROLL] Verified {target_direction} pose (Quality: {int(sharpness)})")
                    except Exception as e:
                        print(f"[ENROLL] Frame processing error: {e}")
        else:
            # Different target pose detected?
            if current_pose is not None and current_pose != "Front" and current_pose != target_direction:
                # Persistent wrong pose: penalty increases
                self.wrong_pose_frames += 1
                if self.wrong_pose_frames > self.max_wrong_pose:
                    print(f"[ENROLL] Pose reset: Head turned to {current_pose} instead of {target_direction}")
                    self.current_buffer = []
                    self.coverage[target_direction] = 0
                    self.wrong_pose_frames = 0
            else:
                # Lost track or neutral: pulse grace counter
                self.missed_frames += 1
                if self.missed_frames > self.max_missed:
                    if len(self.current_buffer) > 0:
                        print(f"[ENROLL] Pose lost. Stabilize your head.")
                        self.current_buffer = []
                        self.coverage[target_direction] = 0
                    self.missed_frames = 0

        is_complete = all(self.coverage[z] >= 100 for z in self.zones)
        if is_complete:
            self.save()

        # Guidance UI
        instruction = "COMPLETE" if is_complete else self.instr_map.get(target_direction, "...")
        if current_pose == target_direction and not is_complete:
            instruction = f"HOLDING... {self.coverage[target_direction]}%"

        return {
            "current_zone": current_pose,
            "target_zone": target_direction,
            "next_instruction": instruction,
            "coverage": self.coverage,
            "progress": sum(self.coverage.values()) / (len(self.zones) * 100),
            "is_complete": is_complete,
            "norm_x": norm_x,
            "norm_y": norm_y
        }

    def save(self):
        if len(self.embeddings) > 0:
            os.makedirs("data", exist_ok=True)
            np.save(self.save_path, np.array(self.embeddings, dtype=object))
            return True
        return False
