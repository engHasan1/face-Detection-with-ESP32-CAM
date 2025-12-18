import cv2
import pickle
import numpy as np
from deepface import DeepFace

# ===== Settings =====
DB_PATH = "face_db.pkl"

MODEL_NAME = "ArcFace"
DETECTOR = "opencv"           # Fast on CPU
SIM_THRESHOLD = 0.60          # Adjust later (0.50 ~ 0.65)
CAMERA_INDEX = 1             # If camera doesn't work, try 1

def l2_normalize(x, eps=1e-10):
    return x / (np.linalg.norm(x) + eps)

def cosine_sim(a, b):
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.dot(a, b))

def best_match(emb, db):
    best_name = "Unknown"
    best_score = -1.0

    for name, embs in db.items():
        if not embs:
            continue
        # Highest similarity with any stored embedding for this person
        score = max(cosine_sim(emb, e) for e in embs)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score >= SIM_THRESHOLD:
        return best_name, best_score
    return "Unknown", best_score

def main():
    # Load DB
    with open(DB_PATH, "rb") as f:
        db = pickle.load(f)

    if not db or all(len(v) == 0 for v in db.values()):
        raise RuntimeError("DB is empty. Run 01_build_face_db_deepface.py first.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Try CAMERA_INDEX = 1")

    print("✅ Live recognition started. Press Q to quit.")
    print(f"Threshold = {SIM_THRESHOLD}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Extract embeddings from current frame (may have multiple faces)
        try:
            reps = DeepFace.represent(
                img_path=frame,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR,
                enforce_detection=False  # So it doesn't stop if no face
            )

            for r in reps:
                # Handle both list and dict return types
                if isinstance(r, list):
                    emb_dict = r[0]
                else:
                    emb_dict = r
                emb = np.array(emb_dict.get("embedding"), dtype=np.float32)
                area = emb_dict.get("facial_area", None)

                name, score = best_match(emb, db)

                # Draw rectangle and name
                if area:
                    x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"{name}  sim={score:.2f}", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        except Exception:
            # If any error occurs, don't stop streaming
            pass

        cv2.imshow("DeepFace ArcFace - Live Recognition", frame)

        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
