import os
import sys
import shutil
import argparse
from pathlib import Path
from typing import List
import cv2
import numpy as np

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.face_engine import FaceEngine

def get_face_embeddings(engine: FaceEngine, img_path: Path) -> List[np.ndarray]:
    """Extracts all face embeddings from a given image file."""
    try:
        faces = engine.extract_faces_from_file(str(img_path))
        return [f["embedding"] for f in faces]
    except Exception as e:
        print(f"[!] Error reading {img_path.name}: {e}")
        return []

def main():
    parser = argparse.ArgumentParser(
        description="Direct Face Matcher: Scans folders directly and copies matches to an output folder without database indexing."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default="fresher2026",
        help="Path to folder containing photos (can have nested subfolders)",
    )
    parser.add_argument(
        "--ref-dir",
        type=str,
        default="reference_photos",
        help="Folder containing your reference photo(s)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="matched_output",
        help="Destination folder where matching photos will be saved",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.40,
        help="Cosine similarity threshold (0.52=Strong, 0.40=Likely/Good, 0.35=Lenient)",
    )

    args = parser.parse_args()

    source_dir = Path(args.source_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not source_dir.exists():
        print(f"[ERROR] Source folder does not exist: {source_dir}")
        return

    ref_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect Reference Images
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPG", ".JPEG", ".PNG"}
    ref_files = [f for f in ref_dir.iterdir() if f.is_file() and f.suffix in valid_exts]

    if not ref_files:
        print(f"==================================================================")
        print(f"[*] Reference folder empty: {ref_dir}")
        print(f"[*] Please put 1 or more reference photos inside: '{ref_dir}'")
        print(f"[*] Then run: python direct_match.py")
        print(f"==================================================================")
        return

    print(f"[*] Initializing Face Recognition Engine (InsightFace)...")
    engine = FaceEngine.get_instance()

    print(f"[*] Loading reference face(s) from: {ref_dir.name} ({len(ref_files)} images found)...")
    target_embeddings = []
    for rf in ref_files:
        embs = get_face_embeddings(engine, rf)
        if embs:
            target_embeddings.extend(embs)
            print(f"  + Loaded {len(embs)} face(s) from {rf.name}")
        else:
            print(f"  - No face detected in {rf.name}")

    if not target_embeddings:
        print("[ERROR] No face detected in any of the reference photos. Please check your reference images.")
        return

    print(f"[OK] Total reference face embeddings loaded: {len(target_embeddings)}")
    print(f"[*] Similarity Threshold: {args.threshold}")
    print(f"[*] Output Directory: {output_dir}")
    print(f"[*] Scanning source folder: {source_dir}\n")

    # 2. Walk folder by folder
    total_scanned = 0
    matched_count = 0

    # Get all subdirectories or root
    for root, dirs, files in os.walk(source_dir):
        current_path = Path(root)
        image_files = [f for f in files if Path(f).suffix in valid_exts]

        if not image_files:
            continue

        rel_folder = current_path.relative_to(source_dir)
        print(f"\n---> Scanning Folder: [{rel_folder}] ({len(image_files)} photos)")

        for idx, filename in enumerate(image_files, 1):
            total_scanned += 1
            img_path = current_path / filename

            # Extract faces
            detected_faces = get_face_embeddings(engine, img_path)
            is_match = False
            best_score = 0.0

            if detected_faces:
                # Compare each face in image with all reference embeddings
                for face_emb in detected_faces:
                    for ref_emb in target_embeddings:
                        # Inner product / Cosine similarity since both are L2-normalized
                        sim = float(np.dot(face_emb, ref_emb))
                        if sim > best_score:
                            best_score = sim
                        if sim >= args.threshold:
                            is_match = True

            if is_match:
                matched_count += 1
                # Destination filename (avoid overwriting if duplicate names exist across folders)
                dest_name = f"{current_path.name}_{filename}" if current_path != source_dir else filename
                dest_file = output_dir / dest_name
                
                shutil.copy2(img_path, dest_file)
                print(f"  [MATCH #{matched_count}] ({best_score:.3f}) Copied: {filename} -> {dest_file.name}")
            else:
                if idx % 25 == 0 or idx == len(image_files):
                    print(f"  ... checked {idx}/{len(image_files)} photos (Matches found so far: {matched_count})", end="\r")

    print("\n\n" + "=" * 60)
    print(f"[COMPLETED] Scan Finished!")
    print(f"Total Photos Scanned: {total_scanned}")
    print(f"Total Matches Found & Copied: {matched_count}")
    print(f"Matched Photos Saved in: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
