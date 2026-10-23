import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
import threading
import numpy as np

import faiss
from tqdm import tqdm

from src.config import PROCESSED_PHOTOS_DIR, FAISS_INDEX_PATH, GDRIVE_DIR
from src.database import (
    init_db,
    get_photo_by_gdrive_id,
    get_photo_by_original_name,
    get_next_photo_number,
    get_next_event_photo_number,
    create_or_get_event,
    insert_photo,
    insert_face,
    get_stats
)
from src.face_engine import FaceEngine
from src.gdrive_service import GDriveService

# 512-dimensional vector for InsightFace ArcFace models
EMBEDDING_DIM = 512

# Global live sync progress state
GLOBAL_SYNC_PROGRESS = {
    "is_running": False,
    "event_id": None,
    "event_name": "",
    "phase": "idle",
    "current": 0,
    "total": 0,
    "percentage": 0,
    "message": ""
}

class StockIndexer:
    def __init__(self):
        init_db()
        self.face_engine = FaceEngine.get_instance()
        self.index = self._load_or_create_index()
        self.gdrive_service = GDriveService()

    def _load_or_create_index(self) -> faiss.IndexFlatIP:
        if FAISS_INDEX_PATH.exists():
            try:
                index = faiss.read_index(str(FAISS_INDEX_PATH))
                return index
            except Exception as e:
                print(f"[Warning] Failed to read existing FAISS index, creating new: {e}")
        # IndexFlatIP calculates inner product, which equals cosine similarity for normalized vectors
        return faiss.IndexFlatIP(EMBEDDING_DIM)

    def init_index(self):
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.save_index()

    def rebuild_index_from_db(self):
        """
        Reconstructs the FAISS vector index cleanly from the embeddings stored in SQLite,
        re-assigning sequential vector_index positions so deletions never leave ghost vectors.
        """
        from src.database import get_connection
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, embedding FROM faces WHERE embedding IS NOT NULL ORDER BY id ASC")
        rows = cursor.fetchall()
        
        updated_pairs = []
        vec_idx = 0
        for row in rows:
            face_id = row[0]
            emb_blob = row[1]
            if emb_blob:
                emb = np.frombuffer(emb_blob, dtype=np.float32)
                if emb.shape[0] == EMBEDDING_DIM:
                    emb_matrix = np.expand_dims(emb, axis=0)
                    self.index.add(emb_matrix)
                    updated_pairs.append((vec_idx, face_id))
                    vec_idx += 1

        cursor.executemany("UPDATE faces SET vector_index = ? WHERE id = ?", updated_pairs)
        conn.commit()
        conn.close()
        self.save_index()

    def save_index(self):
        faiss.write_index(self.index, str(FAISS_INDEX_PATH))


    def sync_local_event(
        self,
        folder_path: str,
        event_name: str,
        fresh_reset: bool = False
    ) -> dict:
        """
        Local Event Pipeline:
        1. Reads photos from local disk path.
        2. Creates or gets event with source_type='local'.
        3. Copies files to data/processed_photos/<event_id>/ with sequential naming (photo_0001.jpg...).
        4. Detects faces, extracts ArcFace 512-D embeddings and adds to FAISS + SQLite.
        5. Tracks live progress via GLOBAL_SYNC_PROGRESS.
        """
        import cv2
        import shutil
        from src.database import reset_event_photos

        global GLOBAL_SYNC_PROGRESS

        src_dir = Path(folder_path).resolve()
        if not src_dir.exists() or not src_dir.is_dir():
            raise ValueError(f"Folder path does not exist or is not a directory: {folder_path}")

        event_name_clean = event_name.strip() if event_name and event_name.strip() else src_dir.name
        
        GLOBAL_SYNC_PROGRESS.update({
            "is_running": True,
            "event_id": None,
            "event_name": event_name_clean,
            "phase": "validating",
            "current": 0,
            "total": 0,
            "percentage": 0,
            "message": f"Scanning local folder '{src_dir}'..."
        })

        try:
            valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            # Recursively find images
            all_files = sorted([
                f for f in src_dir.rglob("*")
                if f.is_file() and f.suffix.lower() in valid_exts
            ])

            if not all_files:
                raise ValueError(f"No valid image files found in '{folder_path}'")

            # Create or get event
            folder_key = str(src_dir)
            event = create_or_get_event(name=event_name_clean, folder_id=folder_key, source_type="local")
            event_id = event["id"]
            GLOBAL_SYNC_PROGRESS["event_id"] = event_id
            GLOBAL_SYNC_PROGRESS["event_name"] = event_name_clean

            # Target directory for this event's photos
            event_target_dir = PROCESSED_PHOTOS_DIR / f"event_{event_id}"
            event_target_dir.mkdir(parents=True, exist_ok=True)

            if fresh_reset:
                GLOBAL_SYNC_PROGRESS.update({
                    "phase": "resetting",
                    "message": "Clearing existing event photos and rebuilding index..."
                })
                reset_event_photos(event_id)
                self.rebuild_index_from_db()

            # Find unindexed files
            to_process = []
            skipped_count = 0
            for f in all_files:
                existing = get_photo_by_original_name(f.name, event_id=event_id)
                if existing and not fresh_reset:
                    skipped_count += 1
                else:
                    to_process.append(f)

            total_items = len(to_process)
            if total_items == 0:
                stats = get_stats()
                GLOBAL_SYNC_PROGRESS.update({
                    "is_running": False,
                    "phase": "completed",
                    "current": 0,
                    "total": 0,
                    "percentage": 100,
                    "message": f"Local Event '{event_name_clean}' is fully up to date ({skipped_count} photos already indexed)."
                })
                return {
                    "source": "local",
                    "event_id": event_id,
                    "event_name": event_name_clean,
                    "duplicates_removed": 0,
                    "files_renamed": 0,
                    "newly_processed_photos": 0,
                    "skipped_existing_photos": skipped_count,
                    "newly_detected_faces": 0,
                    "total_photos": stats["total_photos"],
                    "total_faces": stats["total_faces"],
                    "faiss_total_vectors": self.index.ntotal
                }

            GLOBAL_SYNC_PROGRESS.update({
                "phase": "indexing",
                "current": 0,
                "total": total_items,
                "percentage": 0,
                "message": f"Processing {total_items} local photos..."
            })

            processed_count = 0
            new_faces_count = 0

            for idx, file_path in enumerate(to_process, start=1):
                next_num = get_next_event_photo_number(event_id)
                ext = file_path.suffix.lower()
                numbered_filename = f"photo_{next_num:04d}{ext}"
                dest_path = event_target_dir / numbered_filename

                # Copy in full original quality
                shutil.copy2(file_path, dest_path)

                # Decode & analyze brightness
                img_bgr = cv2.imread(str(dest_path))
                if img_bgr is None:
                    continue

                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                img_brightness = round(float(gray.mean()), 1)

                faces = self.face_engine.extract_faces_from_image(img_bgr)

                # Relative subfolder path if any
                try:
                    rel_sub = str(file_path.relative_to(src_dir).parent)
                    subfolder_path = "" if rel_sub == "." else rel_sub
                except Exception:
                    subfolder_path = ""

                photo_id = insert_photo(
                    photo_number=next_num,
                    numbered_filename=numbered_filename,
                    original_filename=file_path.name,
                    original_path=str(file_path),
                    stored_path=str(dest_path),
                    face_count=len(faces),
                    source_type="local",
                    gdrive_file_id=None,
                    event_id=event_id,
                    section_name="Local",
                    subfolder_path=subfolder_path,
                    brightness=img_brightness
                )

                for face in faces:
                    emb = face["embedding"]
                    vector_idx = self.index.ntotal
                    emb_matrix = np.expand_dims(emb, axis=0).astype(np.float32)
                    self.index.add(emb_matrix)

                    insert_face(
                        photo_id=photo_id,
                        vector_index=vector_idx,
                        bbox=face["bbox"],
                        det_score=face["det_score"],
                        embedding=emb
                    )
                    new_faces_count += 1

                processed_count += 1
                pct = int((processed_count / total_items) * 100)
                GLOBAL_SYNC_PROGRESS.update({
                    "current": processed_count,
                    "percentage": pct,
                    "message": f"Processed {file_path.name} -> {numbered_filename} ({len(faces)} faces) — {processed_count}/{total_items} ({pct}%)"
                })

                # Save FAISS index checkpoint every 25 photos so unexpected shutdowns don't lose progress
                if processed_count % 25 == 0:
                    self.save_index()

            self.save_index()
            stats = get_stats()

            GLOBAL_SYNC_PROGRESS.update({
                "is_running": False,
                "phase": "completed",
                "current": processed_count,
                "total": total_items,
                "percentage": 100,
                "message": f"Completed! {processed_count} photo(s) added, {new_faces_count} face(s) registered."
            })

            return {
                "source": "local",
                "event_id": event_id,
                "event_name": event_name_clean,
                "duplicates_removed": 0,
                "files_renamed": processed_count,
                "newly_processed_photos": processed_count,
                "skipped_existing_photos": skipped_count,
                "newly_detected_faces": new_faces_count,
                "total_photos": stats["total_photos"],
                "total_faces": stats["total_faces"],
                "faiss_total_vectors": self.index.ntotal
            }

        except Exception as e:
            GLOBAL_SYNC_PROGRESS.update({
                "is_running": False,
                "phase": "error",
                "message": f"Error: {str(e)}"
            })
            raise e

    def sync_event_from_gdrive(self, folder_id: str, custom_event_name: Optional[str] = None, fresh_reset: bool = False) -> dict:
        """
        High-Performance 1-Click Autonomous Event Pipeline:
        1. Validates permissions & event details.
        2. If fresh_reset is True, wipes existing database & FAISS entries for this event and forces fresh photo_0001 numbering.
        3. Auto-removes duplicates.
        4. Auto-renames Drive files sequentially (photo_0001.jpg... or continuing from max_existing).
        5. High-speed multi-threaded prefetching queue with real-time progress updates.
        6. In-Memory fast processing with optimized image scaling & retry backoffs.
        """
        import cv2
        from src.database import reset_event_photos

        global GLOBAL_SYNC_PROGRESS

        cleaned_folder_id = self.gdrive_service.extract_folder_id(folder_id)

        GLOBAL_SYNC_PROGRESS.update({
            "is_running": True,
            "event_id": None,
            "event_name": custom_event_name or "Syncing Event...",
            "phase": "validating",
            "current": 0,
            "total": 0,
            "percentage": 0,
            "message": "Validating Google Drive permissions..."
        })

        try:
            # 1. Determine Event Name & Validate Permissions
            perm_check = self.gdrive_service.check_folder_permission(cleaned_folder_id)
            if not perm_check.get("ok"):
                raise RuntimeError(f"Google Drive Error: {perm_check.get('error')}")
            
            if not perm_check.get("can_edit"):
                account = perm_check.get("account_email") or "Service Account"
                raise RuntimeError(
                    f"Permission Denied: Account '{account}' does not have 'Editor' access to this Google Drive folder. "
                    f"Please open Google Drive, right click the folder -> Share, and grant '{account}' the 'Editor' role."
                )

            if custom_event_name and custom_event_name.strip():
                event_name = custom_event_name.strip()
            else:
                folder_info = self.gdrive_service.get_folder_details(cleaned_folder_id)
                event_name = folder_info.get("name") or f"Event_{cleaned_folder_id[:6]}"

            event = create_or_get_event(name=event_name, folder_id=cleaned_folder_id, source_type="gdrive")
            event_id = event["id"]
            GLOBAL_SYNC_PROGRESS["event_id"] = event_id
            GLOBAL_SYNC_PROGRESS["event_name"] = event_name

            print(f"=== Starting Autonomous Turbo Sync for Event: '{event_name}' (ID: {event_id}, Fresh Reset: {fresh_reset}) ===")

            # Optional: Clean wipe if user requested Fresh Reset
            if fresh_reset:
                GLOBAL_SYNC_PROGRESS.update({
                    "phase": "resetting",
                    "message": "Resetting existing database records and vector index for this event..."
                })
                print(f"[Reset] Wiping previous photo and face records for Event ID {event_id}...")
                reset_event_photos(event_id)
                self.rebuild_index_from_db()

            # 2. Recursive Crawl, Duplicate Detection & Auto-Trash
            GLOBAL_SYNC_PROGRESS.update({
                "phase": "duplicates",
                "message": "Scanning all subfolders & removing duplicates in Google Drive..."
            })
            dup_report = self.gdrive_service.find_and_clean_duplicates(cleaned_folder_id, auto_delete=True)
            print(f"Duplicate cleanup across folders: {dup_report['duplicates_found']} found, {dup_report['duplicates_deleted']} cleaned.")

            # 3. Section-Aware Recursive Drive Renaming (<SectionName>_0001.jpg)
            GLOBAL_SYNC_PROGRESS.update({
                "phase": "renaming",
                "message": "Organizing photo sequence section-by-section on Google Drive..."
            })
            rename_report = self.gdrive_service.batch_rename_folder(cleaned_folder_id, fresh_reset=fresh_reset)
            print(f"Drive Renaming: {rename_report['renamed_count']} files organized section-by-section.")

            # 4. Fetch Cleaned, Renamed & Section-Tagged File List
            folder_files = self.gdrive_service.crawl_folder_recursive(cleaned_folder_id)
            print(f"Found {len(folder_files)} photo(s) across all Drive subfolders ready for in-memory indexing.")

            # Filter unindexed files
            to_process = []
            skipped_count = 0
            for file_meta in folder_files:
                gdrive_id = file_meta["id"]
                if not fresh_reset and get_photo_by_gdrive_id(gdrive_id):
                    skipped_count += 1
                else:
                    to_process.append(file_meta)

            processed_count = 0
            new_faces_count = 0

            if not to_process:
                self.save_index()
                stats = get_stats()
                GLOBAL_SYNC_PROGRESS.update({
                    "is_running": False,
                    "phase": "completed",
                    "current": 0,
                    "total": 0,
                    "percentage": 100,
                    "message": f"Event '{event_name}' is fully up to date ({skipped_count} photos already indexed across all sections)."
                })
                return {
                    "source": "gdrive",
                    "event_id": event_id,
                    "event_name": event_name,
                    "duplicates_removed": dup_report.get("duplicates_deleted", 0),
                    "files_renamed": rename_report.get("renamed_count", 0),
                    "newly_processed_photos": 0,
                    "skipped_existing_photos": skipped_count,
                    "newly_detected_faces": 0,
                    "total_photos": stats["total_photos"],
                    "total_faces": stats["total_faces"],
                    "faiss_total_vectors": self.index.ntotal
                }

            total_items = len(to_process)
            GLOBAL_SYNC_PROGRESS.update({
                "phase": "indexing",
                "current": 0,
                "total": total_items,
                "percentage": 0,
                "message": f"Starting turbo indexing of {total_items} photo(s)..."
            })

            # Multi-threaded download pipeline (using 4 parallel workers with thread-isolated Drive clients)
            prefetch_queue = queue.Queue(maxsize=12)
            stop_token = object()

            def download_worker():
                try:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        def fetch_task(file_meta):
                            gid = file_meta["id"]
                            try:
                                raw_bytes = self.gdrive_service.get_photo_bytes(gid)
                                return (file_meta, raw_bytes, None)
                            except Exception as err:
                                return (file_meta, None, err)

                        futures = [pool.submit(fetch_task, f_meta) for f_meta in to_process]
                        for fut in as_completed(futures):
                            prefetch_queue.put(fut.result())
                except Exception as e:
                    print(f"[Worker Error] Prefetch pool error: {e}")
                finally:
                    prefetch_queue.put(stop_token)

            downloader_thread = threading.Thread(target=download_worker, daemon=True)
            downloader_thread.start()

            progress_bar = tqdm(total=total_items, desc=f"Turbo Indexing Event '{event_name}'")

            while True:
                item = prefetch_queue.get()
                if item is stop_token:
                    break

                file_meta, raw_bytes, err = item
                gdrive_id = file_meta["id"]
                current_drive_name = file_meta.get("name", f"{gdrive_id}.jpg")
                section_name = file_meta.get("section_name", "Photo")
                subfolder_path = file_meta.get("subfolder_path", "")

                if err or raw_bytes is None:
                    print(f"\n[Warning] Could not stream {current_drive_name}: {err}")
                    progress_bar.update(1)
                    processed_count += 1
                    pct = int((processed_count / total_items) * 100)
                    GLOBAL_SYNC_PROGRESS.update({
                        "current": processed_count,
                        "percentage": pct,
                        "message": f"Failed {current_drive_name}, continuing... ({processed_count}/{total_items})"
                    })
                    continue

                # In-memory image decode
                nparr = np.frombuffer(raw_bytes, np.uint8)
                img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    print(f"\n[Warning] Could not decode {current_drive_name}")
                    progress_bar.update(1)
                    processed_count += 1
                    pct = int((processed_count / total_items) * 100)
                    GLOBAL_SYNC_PROGRESS.update({
                        "current": processed_count,
                        "percentage": pct,
                        "message": f"Could not decode {current_drive_name} ({processed_count}/{total_items})"
                    })
                    continue

                # Event photo numbering starts clean for each event or continues sequentially
                next_num = get_next_event_photo_number(event_id)
                ext = Path(current_drive_name).suffix.lower() or ".jpg"
                numbered_filename = f"photo_{next_num:04d}{ext}"

                # Calculate brightness (grayscale mean)
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                img_brightness = round(float(gray.mean()), 1)

                # Fast face extraction with automatic scaling
                faces = self.face_engine.extract_faces_from_image(img_bgr)
                gdrive_link = file_meta.get("webViewLink") or f"https://drive.google.com/file/d/{gdrive_id}/view"

                photo_id = insert_photo(
                    photo_number=next_num,
                    numbered_filename=numbered_filename,
                    original_filename=current_drive_name,
                    original_path=f"gdrive://{cleaned_folder_id}/{subfolder_path + '/' if subfolder_path else ''}{current_drive_name}",
                    stored_path=gdrive_link,
                    face_count=len(faces),
                    source_type="gdrive",
                    gdrive_file_id=gdrive_id,
                    event_id=event_id,
                    section_name=section_name,
                    subfolder_path=subfolder_path,
                    brightness=img_brightness
                )

                for face in faces:
                    emb = face["embedding"]
                    vector_idx = self.index.ntotal
                    emb_matrix = np.expand_dims(emb, axis=0).astype(np.float32)
                    self.index.add(emb_matrix)

                    insert_face(
                        photo_id=photo_id,
                        vector_index=vector_idx,
                        bbox=face["bbox"],
                        det_score=face["det_score"],
                        embedding=emb
                    )
                    new_faces_count += 1

                processed_count += 1
                progress_bar.update(1)
                pct = int((processed_count / total_items) * 100)
                GLOBAL_SYNC_PROGRESS.update({
                    "current": processed_count,
                    "percentage": pct,
                    "message": f"Indexed {numbered_filename} ({len(faces)} faces) — {processed_count}/{total_items} ({pct}%)"
                })

                # Save FAISS checkpoint every 25 photos
                if processed_count % 25 == 0:
                    self.save_index()

            progress_bar.close()
            downloader_thread.join()

            self.save_index()
            stats = get_stats()

            GLOBAL_SYNC_PROGRESS.update({
                "is_running": False,
                "phase": "completed",
                "current": processed_count,
                "total": total_items,
                "percentage": 100,
                "message": f"Sync completed! {processed_count} photo(s) indexed, {new_faces_count} face(s) registered."
            })

            return {
                "source": "gdrive",
                "event_id": event_id,
                "event_name": event_name,
                "duplicates_removed": dup_report.get("duplicates_deleted", 0),
                "files_renamed": rename_report.get("renamed_count", 0),
                "newly_processed_photos": processed_count,
                "skipped_existing_photos": skipped_count,
                "newly_detected_faces": new_faces_count,
                "total_photos": stats["total_photos"],
                "total_faces": stats["total_faces"],
                "faiss_total_vectors": self.index.ntotal
            }

        except Exception as e:
            GLOBAL_SYNC_PROGRESS.update({
                "is_running": False,
                "phase": "error",
                "message": f"Error: {str(e)}"
            })
            raise e



