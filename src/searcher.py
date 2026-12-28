import cv2
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from pathlib import Path

from src.config import (
    FAISS_INDEX_PATH,
    TIER_STRONG, TIER_LIKELY,
    TIER_NORMAL_MIN, TIER_EXCEPTION_MIN, TIER_FLOOR,
    DARK_BRIGHTNESS_MAX, SMALL_FACE_MAX_DIM,
    CROWD_FACE_COUNT, CROWD_SIM_THRESHOLD, MIN_FACE_SIZE
)
from src.database import get_faces_by_vector_indices
from src.face_engine import FaceEngine


# ── Condition Helpers ────────────────────────────────────────────────────────

def _is_dark_image(img_bgr: np.ndarray) -> bool:
    """Returns True if mean grayscale brightness < DARK_BRIGHTNESS_MAX (60/255)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < DARK_BRIGHTNESS_MAX


def _is_small_face(bbox_x1, bbox_y1, bbox_x2, bbox_y2) -> tuple:
    """
    Returns (is_small: bool, max_dim: float).
    Small = max(width, height) < SMALL_FACE_MAX_DIM (200px).
    """
    w = max(0.0, float(bbox_x2 - bbox_x1)) if all(v is not None for v in [bbox_x1, bbox_x2]) else 0.0
    h = max(0.0, float(bbox_y2 - bbox_y1)) if all(v is not None for v in [bbox_y1, bbox_y2]) else 0.0
    max_dim = max(w, h)
    return max_dim < SMALL_FACE_MAX_DIM, max_dim


def _get_condition(is_dark: bool, is_small: bool) -> str:
    """Returns human-readable match condition string."""
    if is_dark and is_small:
        return "dark+small_face"
    elif is_dark:
        return "dark_photo"
    elif is_small:
        return "small_face"
    return "normal"


def _effective_min(is_dark: bool, is_small: bool, face_count: int = 1) -> float:
    """
    Returns the minimum similarity required to accept a match.
    Synchronized directly with calibrated benchmark standards:
      - Strict crowd (>= 12 faces): >= 0.45
      - Moderate crowd (>= 4 faces) with small face (< 180px): >= 0.44
      - Standard baseline: >= 0.40
      - Dark exception solo portraits only: >= 0.36
    """
    if face_count >= CROWD_FACE_COUNT:
        return CROWD_SIM_THRESHOLD
    if face_count >= 4 and is_small:
        return 0.44
    if is_dark and face_count <= 2:
        return 0.36
    return TIER_NORMAL_MIN  # 0.40


def _assign_tier(score: float, is_dark: bool, is_small: bool) -> Dict[str, str]:
    """
    Assigns match tier based on score + conditions.

    Tier   | Normal threshold | Exception threshold
    -------+------------------+-------------------
    strong | >= 0.48          | >= 0.48
    likely | >= 0.40          | >= 0.40
    possible| N/A (rejected)  | >= 0.27
    """
    if score >= TIER_STRONG:
        return {"tier": "strong",   "label": "Strong Match",   "color": "green"}
    elif score >= TIER_LIKELY:
        return {"tier": "likely",   "label": "Likely Match",   "color": "amber"}
    elif score >= TIER_EXCEPTION_MIN and (is_dark or is_small):
        cond = _get_condition(is_dark, is_small)
        return {
            "tier":  "possible",
            "label": f"Possible Match ({cond})",
            "color": "orange"
        }
    return {"tier": "rejected", "label": "No Match", "color": "red"}


# ── Main Searcher ────────────────────────────────────────────────────────────

class FaceSearcher:
    def __init__(self):
        self.face_engine = FaceEngine.get_instance()
        self.index: Optional[faiss.IndexFlatIP] = None
        self.reload_index()

    def reload_index(self):
        if FAISS_INDEX_PATH.exists():
            self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        else:
            self.index = None

    def search_by_reference_images(
        self,
        images_bgr: List[np.ndarray],
        top_k: int = 100,
        event_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Smart Brightness-Aware & Face-Size-Aware Search with Multi-Reference OR-Logic.

        Threshold rules (based on real DSC event photo testing):
          Normal  (good light + face >= 200px) : similarity >= 0.40 to accept
          Exception (dark photo OR small face)  : similarity >= 0.27 to accept
          Absolute floor                        : < 0.27 → always rejected

        Tiers (same for all conditions):
          strong   >= 0.48  (green)
          likely   >= 0.40  (amber)
          possible >= 0.27  (orange) — only shown when exception condition is met
        """
        if self.index is None or self.index.ntotal == 0:
            self.reload_index()
            if self.index is None or self.index.ntotal == 0:
                return {"results": [], "tier_counts": {}, "total_matches": 0}

        # ── Extract query embeddings with primary face auto-isolation ────────
        raw_embeddings = []
        for img in images_bgr:
            faces = self.face_engine.extract_faces_from_image(img)
            if faces:
                # If image contains multiple faces (group shot/photobombers),
                # pick the largest face by bounding box area (foreground primary face)
                if len(faces) == 1:
                    primary = faces[0]
                else:
                    primary = max(
                        faces,
                        key=lambda fc: ((fc["bbox"][2] - fc["bbox"][0]) * (fc["bbox"][3] - fc["bbox"][1]))
                    )
                raw_embeddings.append(primary["embedding"])

        if not raw_embeddings:
            return {"results": [], "tier_counts": {}, "total_matches": 0}

        # ── Reference Outlier Filtering (if 3+ references provided) ───────────
        # Automatically discard any reference photo that fails correlation (< 0.35)
        # with the remaining reference photos (e.g. accidental wrong person uploaded)
        ref_embeddings = []
        if len(raw_embeddings) >= 3:
            for i in range(len(raw_embeddings)):
                sims = [
                    float(np.dot(raw_embeddings[i], raw_embeddings[j]))
                    for j in range(len(raw_embeddings))
                    if i != j
                ]
                if np.mean(sims) >= 0.35:
                    ref_embeddings.append(raw_embeddings[i])
        
        if not ref_embeddings:
            ref_embeddings = raw_embeddings

        # ── Multi-Reference OR Logic — FAISS search per reference ─────────────
        # Use deep candidate pool (1000) so large events are never truncated
        k = min(max(top_k * 4, 1000), self.index.ntotal)
        score_map: Dict[int, float] = {}

        # ── Multi-Reference Consistency Tracking ──────────────────────────────
        # When user provides 2+ reference photos of the same person, genuine matches
        # correlate with all references (min_sim >= 0.25).
        # False positives (e.g. background faces matching 1 angle by chance) have low
        # correlation with the remaining reference angles (min_sim < 0.25) and are pruned.
        ref_scores_per_vector: Dict[int, List[float]] = {}
        for emb in ref_embeddings:
            q_vec = np.expand_dims(emb.astype(np.float32), axis=0)
            scores, indices = self.index.search(q_vec, k)
            for score, idx in zip(scores[0], indices[0]):
                idx = int(idx)
                sc  = float(score)
                if idx >= 0:
                    if idx not in ref_scores_per_vector:
                        ref_scores_per_vector[idx] = []
                    ref_scores_per_vector[idx].append(sc)

        score_map: Dict[int, float] = {}
        num_refs = len(ref_embeddings)

        # ── Multi-Reference Consensus Filter ──────────────────────────────────
        # Exact same rules as batch_match_persons.py:evaluate_face_match()
        borderline_vidx: set = set()   # candidates that passed only via exception (face_count check deferred)

        for v_idx, scores_list in ref_scores_per_vector.items():
            max_sc = max(scores_list)
            mean_sc = float(np.mean(scores_list))
            spread = max(scores_list) - min(scores_list)

            # Absolute floor — reject garbage matches
            if max_sc < 0.36:
                continue

            if num_refs >= 2:
                if max_sc < 0.50 and mean_sc < 0.41:
                    # Exception (mirrors testing script):
                    # allow if high single-angle match, tight spread, but we still need
                    # to verify face_count <= 3 later (deferred to per-face loop)
                    if max_sc >= 0.40 and spread <= 0.20:
                        borderline_vidx.add(v_idx)   # mark for face_count check
                    else:
                        continue  # genuine consensus failure

            score_map[v_idx] = max_sc

        if not score_map:
            return {"results": [], "tier_counts": {}, "total_matches": 0}

        # ── Fetch DB metadata ─────────────────────────────────────────────────
        db_faces = get_faces_by_vector_indices(list(score_map.keys()), event_id=event_id)

        # ── Apply brightness + face-size rules per face ───────────────────────
        photos_dict: Dict[int, Dict[str, Any]] = {}

        for face_info in db_faces:
            photo_id   = face_info["photo_id"]
            vec_idx    = face_info["vector_index"]
            similarity = score_map.get(vec_idx, 0.0)
            fc_count   = face_info.get("face_count") or 1

            # ── Borderline exception: deferred face_count gate ─────────────────
            # Vectors that passed consensus only via the single-angle exception
            # must have face_count <= 3 (mirrors testing script rule exactly)
            if vec_idx in borderline_vidx and fc_count > 3:
                continue

            bx1, by1 = face_info["bbox_x1"], face_info["bbox_y1"]
            bx2, by2 = face_info["bbox_x2"], face_info["bbox_y2"]
            small, max_dim = _is_small_face(bx1, by1, bx2, by2)

            # Brightness check:
            # 1. From database column 'brightness' (saved at index time)
            # 2. If None (legacy indexed photos where brightness column wasn't populated),
            #    treat as potentially dark (True) so dark photos like Photo_0039 are not rejected
            stored_brightness = face_info.get("brightness")
            if stored_brightness is not None:
                dark = float(stored_brightness) < DARK_BRIGHTNESS_MAX
            else:
                dark = True

            # Effective minimum for this face
            min_req = _effective_min(dark, small, fc_count)
            if similarity < min_req:
                continue

            tier_info = _assign_tier(similarity, dark, small)
            if tier_info["tier"] == "rejected":
                continue

            if photo_id not in photos_dict:
                photos_dict[photo_id] = {
                    "photo_id":          photo_id,
                    "photo_number":      face_info["photo_number"],
                    "numbered_filename": face_info["numbered_filename"],
                    "original_filename": face_info["original_filename"],
                    "stored_path":       face_info["stored_path"],
                    "face_count":        face_info["face_count"],
                    "source_type":       face_info.get("source_type", "gdrive"),
                    "gdrive_file_id":    face_info.get("gdrive_file_id"),
                    "event_id":          face_info.get("event_id"),
                    "event_name":        face_info.get("event_name", ""),
                    "section_name":      face_info.get("section_name"),
                    "subfolder_path":    face_info.get("subfolder_path"),
                    "similarity_score":  round(similarity, 4),
                    "percentage":        round(similarity * 100, 1),
                    "tier":              tier_info["tier"],
                    "tier_label":        tier_info["label"],
                    "tier_color":        tier_info["color"],
                    "is_small_face":     small,
                    "is_dark_photo":     dark,
                    "brightness":        stored_brightness,
                    "max_face_dim":      round(max_dim, 1),
                    "match_condition":   _get_condition(dark, small),
                    "matched_faces":     []
                }
            else:
                # Update if this face gives a higher score for this photo
                if similarity > photos_dict[photo_id]["similarity_score"]:
                    photos_dict[photo_id].update({
                        "similarity_score": round(similarity, 4),
                        "percentage":       round(similarity * 100, 1),
                        "tier":             tier_info["tier"],
                        "tier_label":       tier_info["label"],
                        "tier_color":       tier_info["color"],
                        "is_small_face":    small,
                        "is_dark_photo":    dark,
                        "brightness":       stored_brightness,
                        "max_face_dim":     round(max_dim, 1),
                        "match_condition":  _get_condition(dark, small),
                    })

            photos_dict[photo_id]["matched_faces"].append({
                "face_id":       face_info["id"],
                "score":         round(similarity, 4),
                "max_face_dim":  round(max_dim, 1),
                "is_small_face": small,
                "bbox":          [bx1, by1, bx2, by2]
            })

        # ── Sort by similarity descending ─────────────────────────────────────
        sorted_results = sorted(
            photos_dict.values(),
            key=lambda x: x["similarity_score"],
            reverse=True
        )

        # ── Crowd-aware & noise filter ────────────────────────────────────────
        # 1. Ignore tiny background noise faces (< 100px)
        # 2. Dense crowd photos (>= 12 faces): require strict >= 0.45 similarity
        # 3. Large crowd photos (> 10 faces): reject loose possible matches
        filtered = []
        for r in sorted_results:
            fc_cnt = r["face_count"]
            sim = r["similarity_score"]
            dim = r["max_face_dim"]
            
            # Reject tiny background noise
            if dim < MIN_FACE_SIZE:
                continue
                
            # Dense crowd cutoff: require strict similarity
            if fc_cnt >= CROWD_FACE_COUNT and sim < CROWD_SIM_THRESHOLD:
                continue
                
            # Reject loose possible matches in crowded shots
            if fc_cnt > 10 and r["tier"] == "possible":
                continue
                
            filtered.append(r)

        # ── Tier counts for UI ────────────────────────────────────────────────
        tier_counts = {"strong": 0, "likely": 0, "possible": 0}
        for r in filtered:
            if r["tier"] in tier_counts:
                tier_counts[r["tier"]] += 1

        return {
            "results":       filtered,
            "tier_counts":   tier_counts,
            "total_matches": len(filtered),
            "thresholds": {
                "strong":        TIER_STRONG,
                "likely":        TIER_LIKELY,
                "normal_min":    TIER_NORMAL_MIN,
                "exception_min": TIER_EXCEPTION_MIN,
                "floor":         TIER_FLOOR,
                "dark_brightness_max": DARK_BRIGHTNESS_MAX,
                "small_face_max_dim":  SMALL_FACE_MAX_DIM,
            }
        }
