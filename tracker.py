import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Set

# ─────────────────────────────────────────────────────────────────────────────
# FaceTracker: Hybrid Optical Flow + Ghost Blur + Session Identity Cache
#
# Identity Rules:
#   - New/unknown face  → NOT blurred until MobileFaceNet confirms non-vlogger
#   - Confirmed vlogger → NEVER blurred, even when re-entering the frame
#   - Confirmed non-vlogger → blurred IMMEDIATELY on re-detection via cache
# ─────────────────────────────────────────────────────────────────────────────

GHOST_FRAMES   = 15   # Default frames to keep track active
VLOGGER_GHOST_FRAMES = 150 # 5 seconds at 30fps for the locked vlogger
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)

class TrackedFace:
    def __init__(self, tid: int, box: List[int], is_vlogger: bool,
                 identity_confirmed: bool, frame_gray: np.ndarray):
        self.tid = tid
        self.box = box                          # [x1, y1, x2, y2]
        self.is_vlogger = is_vlogger
        self.identity_confirmed = identity_confirmed
        self.disappeared = 0  # Number of frames since last AI detection match
        self.vlogger_score = 5 if is_vlogger and identity_confirmed else 0 # 0-10 scale

        # Seed optical flow points from the centre region of the face
        self.pts = self._seed_points(box, frame_gray)

    def _seed_points(self, box: List[int], gray: np.ndarray) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = box
        roi = gray[max(0, y1):min(gray.shape[0], y2), max(0, x1):min(gray.shape[1], x2)]
        if roi.size == 0:
            return None
        # Good features to track inside the face ROI
        pts = cv2.goodFeaturesToTrack(roi, maxCorners=20, qualityLevel=0.2,
                                      minDistance=5, blockSize=5)
        if pts is None or len(pts) == 0:
            # Fallback: use a grid of points
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            pts = np.array([[[float(cx), float(cy)]]], dtype=np.float32)
        else:
            # Shift back from ROI-local to full-frame coords
            pts[:, :, 0] += x1
            pts[:, :, 1] += y1
        return pts


class FaceTracker:
    def __init__(self, max_disappeared: int = GHOST_FRAMES):
        self.next_id: int = 0
        self.faces: Dict[int, TrackedFace] = {}
        self.max_disappeared = max_disappeared
        self.prev_gray: Optional[np.ndarray] = None
        self.session_cache: Dict[int, bool] = {}
        self.confirmed_non_vlogger_boxes: List[List[int]] = []
        self.vlogger_locked_id: Optional[int] = None
        self.vlogger_anchor_box: Optional[List[int]] = None

    def tick(self, frame: np.ndarray) -> List[Dict]:
        """
        Call every frame BETWEEN detection cycles.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is not None and self.faces:
            self._optical_flow_step(gray)
            # Age all tracks every frame. Only AI-detection re-match resets this.
            for tid in list(self.faces.keys()):
                self.faces[tid].disappeared += 1
                if self.faces[tid].disappeared > self.max_disappeared:
                    if tid == self.vlogger_locked_id:
                        print(f"[TRACKER] Locked Vlogger ID {tid} lost.")
                        self.vlogger_locked_id = None
                    del self.faces[tid]

        self.prev_gray = gray
        return self.get_metadata()

    def reinit(self, frame: np.ndarray,
               detected_boxes: List[List[int]],
               vlogger_indices: List[int] = None,
               recognition_ran: bool = False) -> List[Dict]:
        """
        Call on detection frames. Implements Vlogger-Guard 2.0 Anchor Logic.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vlogger_set: Set[int] = set(vlogger_indices or [])
        
        used_cols = set()
        used_tids = set()
        inheritance_col = -1

        if not detected_boxes:
            self._age_disappeared()
            self.prev_gray = gray
            return self.get_metadata()

        # --- STEP 1: PERMANENT ANCHOR MATCHING ---
        # We always try to match the "Permanent Anchor" first
        if self.vlogger_anchor_box is not None:
            best_iou = 0.20 # Very lenient for the anchor
            best_col = -1
            
            for col, d_box in enumerate(detected_boxes):
                iou = self._iou(self.vlogger_anchor_box, d_box)
                if iou > best_iou:
                    best_iou = iou
                    best_col = col
            
            # If IOU fails, try distance fallback for the anchor
            if best_col == -1:
                best_dist = 250
                a_cent = self._centroid(self.vlogger_anchor_box)
                for col, d_box in enumerate(detected_boxes):
                    d_cent = self._centroid(d_box)
                    dist = np.linalg.norm(np.array(a_cent) - np.array(d_cent))
                    if dist < best_dist:
                        best_dist = dist
                        best_col = col

            if best_col != -1:
                # We found a face matching the anchor!
                inheritance_col = best_col
                
                # If this matches an existing face, update it
                vid = self.vlogger_locked_id
                if vid is not None and vid in self.faces:
                    v_face = self.faces[vid]
                    v_face.box = self._smooth_box(v_face.box, detected_boxes[best_col])
                    v_face.disappeared = 0
                    v_face.vlogger_score = min(10, v_face.vlogger_score + 1)
                    v_face.pts = v_face._seed_points(v_face.box, gray)
                    used_tids.add(vid)
                    used_cols.add(best_col)
                    self.vlogger_anchor_box = v_face.box
                # Else: it's a new ID, it will be handled in Step 3 (Inheritance)

        # --- STEP 2: IOU MATCHING FOR OTHERS ---
        t_ids = [tid for tid in self.faces.keys() if tid not in used_tids]
        d_cols = [col for col in range(len(detected_boxes)) if col not in used_cols]
        
        if t_ids and d_cols:
            # First try IOU matching for everyone (more stable than distance)
            for tid in list(t_ids):
                t_face = self.faces[tid]
                best_iou = 0.3
                best_col = -1
                for col in d_cols:
                    if col in used_cols: continue
                    iou = self._iou(t_face.box, detected_boxes[col])
                    if iou > best_iou:
                        best_iou = iou
                        best_col = col
                
                if best_col != -1:
                    t_face.box = self._smooth_box(t_face.box, detected_boxes[best_col])
                    t_face.disappeared = 0
                    t_face.pts = t_face._seed_points(t_face.box, gray)
                    
                    if recognition_ran:
                        is_v_hit = best_col in vlogger_set
                        if self.vlogger_locked_id is not None and tid != self.vlogger_locked_id:
                            is_v_hit = False
                        
                        t_face.vlogger_score = min(10, t_face.vlogger_score + (2 if is_v_hit else -2))
                        t_face.is_vlogger = t_face.vlogger_score >= 4
                        if t_face.vlogger_score >= 8 and self.vlogger_locked_id is None:
                            print(f"[TRACKER] Identity LOCKED to Face ID {tid}")
                            self.vlogger_locked_id = tid
                            self.vlogger_anchor_box = t_face.box

                    used_tids.add(tid)
                    used_cols.add(best_col)
                    t_ids.remove(tid)
                    d_cols.remove(best_col)

        # --- STEP 2.1: DISTANCE FALLBACK ---
        if t_ids and d_cols:
            t_cents = [self._centroid(self.faces[tid].box) for tid in t_ids]
            d_cents = [self._centroid(detected_boxes[col]) for col in d_cols]
            dist_mat = np.linalg.norm(np.array(t_cents)[:, np.newaxis] - np.array(d_cents), axis=2)
            
            rows = dist_mat.min(axis=1).argsort()
            cols = dist_mat.argmin(axis=1)[rows]
            for row, col_idx in zip(rows, cols):
                real_col = d_cols[col_idx]
                if real_col in used_cols: continue
                tid = t_ids[row]
                
                tf = self.faces[tid]
                tf.box = self._smooth_box(tf.box, detected_boxes[real_col])
                tf.disappeared = 0
                tf.pts = tf._seed_points(tf.box, gray)
                
                if recognition_ran:
                    is_v_hit = real_col in vlogger_set
                    if self.vlogger_locked_id is not None and tid != self.vlogger_locked_id:
                        is_v_hit = False
                    tf.vlogger_score = min(10, tf.vlogger_score + (2 if is_v_hit else -2))
                    tf.is_vlogger = tf.vlogger_score >= 4
                    if tf.vlogger_score >= 8 and self.vlogger_locked_id is None:
                        print(f"[TRACKER] Identity LOCKED to Face ID {tid}")
                        self.vlogger_locked_id = tid
                        self.vlogger_anchor_box = tf.box
                
                used_tids.add(tid)
                used_cols.add(real_col)

        # --- STEP 3: REGISTRATION & INHERITANCE ---
        for col in range(len(detected_boxes)):
            if col not in used_cols:
                is_v, confirmed = self._resolve_identity(col, detected_boxes[col], vlogger_set, recognition_ran, True)
                
                # INHERITANCE: If this new detection "re-anchored" the lost vlogger
                if col == inheritance_col:
                    print(f"[TRACKER] Identity ANCHOR inherited by new ID {self.next_id}")
                    is_v, confirmed = True, True
                    self.vlogger_locked_id = self.next_id
                    self.vlogger_anchor_box = detected_boxes[col]
                
                tf = TrackedFace(self.next_id, detected_boxes[col], is_v, confirmed, gray)
                
                if col == inheritance_col: 
                    tf.vlogger_score = 10 # Fully locked immediately
                elif is_v and recognition_ran:
                    # New face identified as vlogger by AI
                    tf.vlogger_score = 6 # Start strong so it unblurs faster
                    if self.vlogger_locked_id is None:
                        print(f"[TRACKER] Identity LOCKED (Instant) to Face ID {self.next_id}")
                        self.vlogger_locked_id = self.next_id
                        self.vlogger_anchor_box = tf.box
                
                self.faces[self.next_id] = tf
                self.next_id += 1

        # --- STEP 4: CLEANUP ---
        for tid in list(self.faces.keys()):
            if tid not in used_tids:
                self.faces[tid].disappeared += 1
                max_d = VLOGGER_GHOST_FRAMES if tid == self.vlogger_locked_id else self.max_disappeared
                if self.faces[tid].disappeared > max_d:
                    if tid == self.vlogger_locked_id:
                        print(f"[TRACKER] Locked Vlogger ID {tid} lost (track deleted).")
                        # NOTE: We DON'T set vlogger_locked_id to None here anymore!
                        # We let the Anchor persist so it can be inherited by a new ID.
                    del self.faces[tid]

        self.prev_gray = gray
        return self.get_metadata()

    def get_metadata(self) -> List[Dict]:
        return [
            {
                "id": tid,
                "x": int(tf.box[0]), "y": int(tf.box[1]),
                "w": int(tf.box[2] - tf.box[0]),
                "h": int(tf.box[3] - tf.box[1]),
                "isVlogger": tf.is_vlogger,
                "confirmed": tf.identity_confirmed,
            }
            for tid, tf in self.faces.items()
        ]

    # ── Private helpers ───────────────────────────────────────────────────────

    def _optical_flow_step(self, gray: np.ndarray):
        """Move all tracked face boxes using sparse LK optical flow."""
        for tid, tf in list(self.faces.items()):
            if tf.pts is None or len(tf.pts) == 0:
                continue

            new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, tf.pts, None, **LK_PARAMS
            )

            if new_pts is None or status is None:
                continue

            good = status.ravel() == 1
            if good.sum() == 0:
                continue

            good_new = new_pts[good]
            good_old = tf.pts[good]

            dx = int(np.mean(good_new[:, 0, 0] - good_old[:, 0, 0]))
            dy = int(np.mean(good_new[:, 0, 1] - good_old[:, 0, 1]))

            fh, fw = gray.shape[:2]
            x1 = max(0, tf.box[0] + dx)
            y1 = max(0, tf.box[1] + dy)
            x2 = min(fw, tf.box[2] + dx)
            y2 = min(fh, tf.box[3] + dy)
            tf.box = [x1, y1, x2, y2]
            tf.pts = good_new.reshape(-1, 1, 2)
            # DO NOT reset disappeared here

    def _age_disappeared(self):
        for tid in list(self.faces.keys()):
            self.faces[tid].disappeared += 1
            if self.faces[tid].disappeared > self.max_disappeared:
                if tid == self.vlogger_locked_id:
                    print(f"[TRACKER] Locked Vlogger ID {tid} lost (aged out).")
                    self.vlogger_locked_id = None
                del self.faces[tid]

    def _resolve_identity(self, det_idx: int, box: List[int],
                          vlogger_set: Set[int], recognition_ran: bool,
                          is_new: bool) -> Tuple[bool, bool]:
        """
        Rules:
        - Recognition ran → use result directly.
        - Recognition didn't run → check session cache via spatial proximity.
        - Brand new face, no cache hit → default NOT blurred (wait for ID).
        """
        if recognition_ran:
            is_v = det_idx in vlogger_set
            return is_v, True

        # GLOBAL COMPETITION: If a vlogger is locked, NO ONE ELSE can be unblurred.
        if self.vlogger_locked_id is not None:
            return False, True

        # Check for non-vlogger cache...
        cent = self._centroid(box)
        for cached_box in self.confirmed_non_vlogger_boxes:
            if np.linalg.norm(np.array(cent) - np.array(self._centroid(cached_box))) < 100:
                return False, True

        return False, False

    def _centroid(self, box: List[int]) -> Tuple[int, int]:
        if not box: return (0, 0)
        x1, y1, x2, y2 = box
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    def _smooth_box(self, old_box: List[int], new_box: List[int], alpha: float = 0.8) -> List[int]:
        return [
            int(alpha * new_box[0] + (1-alpha) * old_box[0]),
            int(alpha * new_box[1] + (1-alpha) * old_box[1]),
            int(alpha * new_box[2] + (1-alpha) * old_box[2]),
            int(alpha * new_box[3] + (1-alpha) * old_box[3])
        ]

    def _iou(self, boxA: List[int], boxB: List[int]) -> float:
        if not boxA or not boxB: return 0.0
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)
