import cv2
import os
import time

# ===== Collection Settings =====
CAMERA_INDEX = 0
OUT_DIR = "dataset_faces"          # A folder will be created inside for each person
TARGET_IMAGES = 40
IMAGES_PER_SECOND = 3              # Change this if you want faster/slower
FACE_SIZE = 160                    # Resize face (160x160)
MARGIN = 20                        # Margin around face when cropping
MIN_FACE_SIZE = 80                 # Ignore very small faces

# Face detector (fast)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def largest_face(faces):
    # faces: list of (x,y,w,h) -> select largest face
    return max(faces, key=lambda b: b[2] * b[3])

def main():
    person_name = input("Enter person name: ").strip()
    if not person_name:
        raise ValueError("Name cannot be empty.")

    person_dir = os.path.join(OUT_DIR, person_name)
    ensure_dir(person_dir)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Try CAMERA_INDEX = 1")

    print(f"✅ Collecting {TARGET_IMAGES} face crops for: {person_name}")
    count = 0
    last_save = 0.0
    interval = 1.0 / max(1, IMAGES_PER_SECOND)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
        )

        if len(faces) > 0:
            x, y, w, h = largest_face(faces)

            # Crop face with margin
            x1 = max(0, x - MARGIN)
            y1 = max(0, y - MARGIN)
            x2 = min(frame.shape[1], x + w + MARGIN)
            y2 = min(frame.shape[0], y + h + MARGIN)

            face_crop = frame[y1:y2, x1:x2]

            # Resize face (before embeddings)
            face_resized = cv2.resize(face_crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)

            # Draw green rectangle for viewing
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Auto-save at a specific rate
            now = time.time()
            if count < TARGET_IMAGES and (now - last_save) >= interval:
                img_path = os.path.join(person_dir, f"{person_name}_{count:03d}.jpg")
                cv2.imwrite(img_path, face_resized)
                count += 1
                last_save = now

        # On-screen information
        cv2.putText(frame, f"{person_name}  {count}/{TARGET_IMAGES}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Face Collector (Cropped + Resized)", frame)

        if count >= TARGET_IMAGES:
            break

        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Done. Saved {count} images in: {person_dir}")

if __name__ == "__main__":
    main()
