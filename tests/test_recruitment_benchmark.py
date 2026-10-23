import os
import sys
import glob
import unittest
import numpy as np
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.face_engine import FaceEngine
from src.config import (
    TIER_STRONG, TIER_LIKELY, TIER_NORMAL_MIN,
    TIER_EXCEPTION_MIN, TIER_FLOOR, DARK_BRIGHTNESS_MAX
)

EXPECTED_OUTPUT_TARGETS = {
    'Photo_0031.jpg',
    'Photo_0032.jpg',
    'Photo_0039.jpg',
    'Photo_0049.jpg',
    'Photo_0050.jpg',
    'Photo_0054.jpg',
    'Photo_0066.jpg'
}

class TestRecruitmentBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.face_engine = FaceEngine.get_instance()
        ref_paths = [
            str(ROOT_DIR / "testing" / "refrence" / "1.jpg"),
            str(ROOT_DIR / "testing" / "refrence" / "2.jpg")
        ]
        cls.ref_embs = []
        for p in ref_paths:
            faces = cls.face_engine.extract_faces_from_file(p)
            assert len(faces) > 0, f"No face found in reference photo {p}"
            cls.ref_embs.append(faces[0]["embedding"])

    def test_01_reference_images_consistency(self):
        """TC-1: Verify high consistency between the two reference images (> 0.75)."""
        emb1, emb2 = self.ref_embs
        sim = float(np.dot(emb1, emb2))
        self.assertGreaterEqual(sim, 0.75, f"Reference consistency too low: {sim:.4f} (expected >= 0.75)")
        print(f"\n[PASS] Reference photos 1.jpg & 2.jpg consistency: {sim:.4f}")

    def test_02_target_photos_identified(self):
        """TC-2: Verify all expected target photos achieve scores above the acceptance threshold."""
        emb1, emb2 = self.ref_embs
        recruitment_dir = ROOT_DIR / "testing" / "Recruitment"

        for target in sorted(EXPECTED_OUTPUT_TARGETS):
            p = str(recruitment_dir / target)
            faces = self.face_engine.extract_faces_from_file(p)
            self.assertGreater(len(faces), 0, f"Expected face not detected in target photo {target}")
            
            max_sim = max(
                max(float(np.dot(emb1, f["embedding"])), float(np.dot(emb2, f["embedding"])))
                for f in faces
            )
            self.assertGreaterEqual(
                max_sim, TIER_FLOOR,
                f"Target photo {target} scored {max_sim:.4f}, below TIER_FLOOR ({TIER_FLOOR})"
            )
            print(f"[PASS] Target photo {target}: max_sim = {max_sim:.4f} (>= {TIER_FLOOR})")

    def test_03_standard_tier_targets(self):
        """TC-3: Standard clear targets must meet or exceed normal min threshold (0.40)."""
        emb1, emb2 = self.ref_embs
        recruitment_dir = ROOT_DIR / "testing" / "Recruitment"
        standard_targets = ['Photo_0031.jpg', 'Photo_0032.jpg', 'Photo_0049.jpg', 'Photo_0050.jpg', 'Photo_0054.jpg']

        for target in standard_targets:
            p = str(recruitment_dir / target)
            faces = self.face_engine.extract_faces_from_file(p)
            max_sim = max(
                max(float(np.dot(emb1, f["embedding"])), float(np.dot(emb2, f["embedding"])))
                for f in faces
            )
            self.assertGreaterEqual(
                max_sim, TIER_NORMAL_MIN,
                f"Target {target} scored {max_sim:.4f}, expected >= {TIER_NORMAL_MIN}"
            )
            print(f"[PASS] Standard Target {target}: score = {max_sim:.4f} (>= {TIER_NORMAL_MIN})")

    def test_04_zero_false_positives_on_crowd(self):
        """TC-4: High-density crowd photos must be strictly rejected below TIER_FLOOR."""
        emb1, emb2 = self.ref_embs
        recruitment_dir = ROOT_DIR / "testing" / "Recruitment"
        challenging_crowd_photos = ['Photo_0052.jpg', 'Photo_0051.jpg', 'Photo_0062.jpg', 'Photo_0059.jpg']

        for crowd_photo in challenging_crowd_photos:
            p = str(recruitment_dir / crowd_photo)
            faces = self.face_engine.extract_faces_from_file(p)
            max_sim = max(
                max(float(np.dot(emb1, f["embedding"])), float(np.dot(emb2, f["embedding"])))
                for f in faces
            )
            self.assertLess(
                max_sim, TIER_FLOOR,
                f"False positive alert: Crowd photo {crowd_photo} scored {max_sim:.4f} >= {TIER_FLOOR}"
            )
            print(f"[PASS] Rejection of {crowd_photo}: score = {max_sim:.4f} (< {TIER_FLOOR})")

    def test_05_complete_dataset_benchmark(self):
        """TC-5: Run search across all 66 recruitment photos ensuring 100% precision & recall."""
        emb1, emb2 = self.ref_embs
        recruitment_files = sorted(glob.glob(str(ROOT_DIR / "testing" / "Recruitment" / "*.*")))

        matched_photos = []
        for p in recruitment_files:
            fname = os.path.basename(p)
            faces = self.face_engine.extract_faces_from_file(p)
            if not faces:
                continue
            max_sim = max(
                max(float(np.dot(emb1, f["embedding"])), float(np.dot(emb2, f["embedding"])))
                for f in faces
            )
            if max_sim >= TIER_FLOOR:
                matched_photos.append(fname)

        # Verify exact matches
        print(f"\n[SUMMARY] Matched Photos ({len(matched_photos)}): {matched_photos}")
        self.assertEqual(set(matched_photos), EXPECTED_OUTPUT_TARGETS)

if __name__ == '__main__':
    unittest.main()
