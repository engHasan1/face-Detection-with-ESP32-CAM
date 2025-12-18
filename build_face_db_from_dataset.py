import os
import pickle
import numpy as np
from deepface import DeepFace

# ===== Settings =====
DATASET_DIR = "dataset"       # Same structure as yours dataset/person_name/*.jpg
DB_PATH = "face_db.pkl"

MODEL_NAME = "ArcFace"
DETECTOR = "opencv"           # Fast on CPU
MAX_IMAGES_PER_PERSON = 40    # Starting point (increase later to 80 or 120)

ENFORCE_DETECTION = False     # Don't stop because of image with no face
VERBOSE = True

def list_images(folder: str):
    exts = (".jpg", ".jpeg", ".png", ".webp")
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(exts):
                paths.append(os.path.join(root, f))
    return sorted(paths)

def main():
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    people = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
    if not people:
        raise RuntimeError("No person folders found inside dataset/")

    print(f"✅ Found people folders: {people}")

    db = {}  # {person: [embedding1, embedding2, ...]}

    for person in people:
        person_dir = os.path.join(DATASET_DIR, person)
        images = list_images(person_dir)[:MAX_IMAGES_PER_PERSON]

        if len(images) == 0:
            print(f"[WARN] No images found for {person}")
            db[person] = []
            continue

        added = 0
        skipped = 0
        db[person] = []

        print(f"\n--- Processing: {person} | images={len(images)} ---")

        for img_path in images:
            try:
                reps = DeepFace.represent(
                    img_path=img_path,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR,
                    enforce_detection=ENFORCE_DETECTION
                )
                # Handle both list and dict return types
                if isinstance(reps, list) and len(reps) > 0:
                    emb_dict = reps[0]
                else:
                    emb_dict = reps
                # Safely extract embedding
                if isinstance(emb_dict, dict) and "embedding" in emb_dict:
                    embedding = emb_dict["embedding"]
                    emb = np.array(embedding, dtype=np.float32)
                else:
                    raise ValueError("Could not extract embedding")
                db[person].append(emb)
                added += 1
            except Exception:
                skipped += 1

        print(f"Result for {person}: added={added}, skipped={skipped}")

    # Save DB
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)

    print(f"\n✅ Face DB saved to: {DB_PATH}")
    for person, embs in db.items():
        print(f"  - {person}: {len(embs)} embeddings")

if __name__ == "__main__":
    main()
