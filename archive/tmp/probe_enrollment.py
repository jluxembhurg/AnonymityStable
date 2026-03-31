import numpy as np
import sys
import os

# Add parent dir to path to import local modules
sys.path.append(os.getcwd())

from enrollment import EnrollmentModule

class MockDetector:
    def detect_faces(self, frame):
        return []

class MockRecognizer:
    def get_vlogger_embedding(self, img): return np.random.rand(128).astype(np.float32)
    def get_spatial_embedding(self, img): return np.random.rand(512).astype(np.float32)

def test_pose_logic():
    # Pass None for detector/recognizer to trigger their init using models
    # Wait, better use mocks for speed
    enrollment = EnrollmentModule(MockDetector(), MockRecognizer())
    
    # 5 Keypoints: 0:L_Eye, 1:R_Eye, 2:Nose, 3:L_Mouth, 4:R_Mouth
    # Front: Eye(100,100) to Eye(200,100). Nose mid-x(150), height-scale needed.
    
    # Let's set some base values
    # EyeMid: 150, 100. MouthMid: 150, 170. FaceHeight = 70.
    # Nose(150, 130). Nose relative pos = (130-100)/70 = 0.42.
    kps_front = np.array([
        [100, 100], [200, 100], [150, 131], [110, 170], [190, 170]
    ], dtype=np.float32)
    
    # 1. Front
    res = {"keypoints": kps_front, "confidence": 0.9, "box": [50, 50, 250, 250]}
    pose, x, y = enrollment.get_pose(None, [res])
    print(f"Front Pose: {pose}, X: {x:.2f}, Y: {y:.2f}")
    assert pose == "Front"

    # 2. Turn Head Left (Nose closer to Right Eye @ index 1)
    kps_left = kps_front.copy()
    kps_left[2, 0] = 185 # Very close to 200 (Right Eye)
    for _ in range(5):
        pose, x, y = enrollment.get_pose(None, [{"keypoints": kps_left, "confidence": 0.9, "box": [50,50,250,250]}])
    print(f"Left Pose: {pose}, X: {x:.2f}, Y: {y:.2f}")
    assert pose == "Left"

    # 3. Look Up (Nose closer to eyes)
    kps_up = kps_front.copy()
    kps_up[2, 1] = 110 # Very close to 100 (Eyes)
    for _ in range(5):
        pose, x, y = enrollment.get_pose(None, [{"keypoints": kps_up, "confidence": 0.9, "box": [50,50,250,250]}])
    print(f"Up Pose: {pose}, X: {x:.2f}, Y: {y:.2f}")
    assert pose == "Up"

    print("\n[SUCCESS] Pose estimation logic verified.")

if __name__ == "__main__":
    test_pose_logic()
