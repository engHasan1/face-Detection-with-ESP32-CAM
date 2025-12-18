from flask import Flask, request, jsonify
import os
from datetime import datetime
import time
import pickle
import numpy as np
import cv2
from deepface import DeepFace

# ===== Google Sheets Configuration =====
USE_GOOGLE_SHEETS = True
SERVICE_ACCOUNT_FILE = "service_account.json"
SPREADSHEET_NAME = "Attendance"
WORKSHEET_NAME = "Sheet1"

# Initialize Google Sheets
ws = None
if USE_GOOGLE_SHEETS:
    try:
        import gspread
        from google.oauth2.service_account import Credentials
        
        SCOPES = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
        gc = gspread.authorize(creds)
        sh = gc.open(SPREADSHEET_NAME)
        ws = sh.worksheet(WORKSHEET_NAME)
        print("✅ Google Sheets connected successfully")
    except Exception as e:
        print(f"⚠️ Google Sheets unavailable: {e}")
        USE_GOOGLE_SHEETS = False

# ===== Flask App =====
app = Flask(__name__)

# ===== Configuration =====
UPLOAD_FOLDER = "received_images"
DB_PATH = "face_db.pkl"
MODEL_NAME = "ArcFace"
DETECTOR = "opencv"
SIM_THRESHOLD = 0.65
COOLDOWN_SECONDS = 5 * 60  # 5 minutes
FLIP_INPUT = True

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===== Load Face Database =====
if not os.path.exists(DB_PATH):
    raise FileNotFoundError("❌ face_db.pkl not found")

with open(DB_PATH, "rb") as f:
    FACE_DB = pickle.load(f)

if not FACE_DB or all(len(v) == 0 for v in FACE_DB.values()):
    raise RuntimeError("❌ Database is empty")

print("✅ Database loaded:", {k: len(v) for k, v in FACE_DB.items()})

# ===== Cooldown Tracker =====
last_seen = {}  # {name: timestamp}

# ===== Helper Functions =====

def safe_name(name: str) -> str:
    """Clean file name"""
    name = (name or "").strip().replace(" ", "_")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    return "".join(ch for ch in name if ch in allowed) or "Unknown"


def l2_normalize(vec, eps=1e-10):
    """Normalize vector"""
    return vec / (np.linalg.norm(vec) + eps)


def cosine_similarity(a, b):
    """Calculate similarity between two vectors"""
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def find_best_match(embedding, database):
    """Find best match in database"""
    best_name = "Unknown"
    best_score = 0.0
    
    for name, embeddings in database.items():
        if not embeddings:
            continue
        
        # Calculate highest similarity with all embeddings for the person
        max_score = max(cosine_similarity(embedding, emb) for emb in embeddings)
        
        if max_score > best_score:
            best_score = max_score
            best_name = name
    
    # Check threshold
    if best_score >= SIM_THRESHOLD:
        return best_name, best_score
    
    return "Unknown", best_score


def check_cooldown(name):
    """Check cooldown period"""
    if name == "Unknown":
        return False, 0
    
    now = time.time()
    last_time = last_seen.get(name)
    
    if last_time and (now - last_time) < COOLDOWN_SECONDS:
        remaining = int(COOLDOWN_SECONDS - (now - last_time))
        return True, remaining
    
    return False, 0


def update_last_seen(name):
    """Update last seen"""
    if name != "Unknown":
        last_seen[name] = time.time()


def log_to_sheets(timestamp, filename, name, similarity, status, ip):
    """Log to Google Sheets"""
    if USE_GOOGLE_SHEETS and ws:
        try:
            ws.append_row([timestamp, filename, name, similarity, status, ip])
        except Exception as e:
            print(f"⚠️ Failed to log to Sheets: {e}")


def detect_face(image_path):
    """Detect if face exists in image"""
    try:
        faces = DeepFace.extract_faces(
            img_path=image_path,
            detector_backend=DETECTOR,
            enforce_detection=False
        )
        return len(faces) > 0
    except:
        return False


def get_face_embedding(image):
    """Extract face embedding"""
    try:
        results = DeepFace.represent(
            img_path=image,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR,
            enforce_detection=True
        )
        
        if not results:
            return None
        
        # Select largest face if there are multiple faces
        if isinstance(results, list):
            def get_area(r):
                fa = r.get("facial_area", {})
                return fa.get("w", 0) * fa.get("h", 0)
            
            face = max(results, key=get_area)
        else:
            face = results
        
        embedding = face.get("embedding")
        if embedding:
            return np.array(embedding, dtype=np.float32)
        
        return None
    except:
        return None


def create_response(recognized, name, similarity, skipped=False, remaining=0):
    """Create unified response"""
    return {
        "status": "success",
        "recognized": recognized,
        "led": "green" if recognized else "red",
        "result": {
            "best_name": name,
            "best_similarity": round(similarity, 4),
            "skipped": skipped,
            "remaining_seconds": remaining
        }
    }


# ===== API Endpoints =====

@app.route("/upload", methods=["POST"])
def upload_image():
    temp_path = None
    
    try:
        # Check for data existence
        if not request.data:
            return jsonify({
                "status": "error",
                "message": "No data provided",
                "recognized": False,
                "led": "red"
            }), 400
        
        # Create timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        timestamp_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Temporarily save image
        temp_path = os.path.join(UPLOAD_FOLDER, f"temp_{timestamp}.jpg")
        with open(temp_path, "wb") as f:
            f.write(request.data)
        
        # Read image
        img = cv2.imread(temp_path)
        if img is None:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({
                "status": "error",
                "message": "Failed to read image",
                "recognized": False,
                "led": "red"
            }), 400
        
        # Flip image if required
        if FLIP_INPUT:
            img = cv2.flip(img, 1)
        
        # Check for face existence
        if not detect_face(img):
            # Delete image - no face
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            
            return jsonify(create_response(False, "NoFace", 0.0)), 200
        
        # Extract embedding
        embedding = get_face_embedding(img)
        if embedding is None:
            # Delete image - failed to extract embedding
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            
            return jsonify(create_response(False, "NoFace", 0.0)), 200
        
        # Search for match
        pred_name, similarity = find_best_match(embedding, FACE_DB)
        
        # Check cooldown
        in_cooldown, remaining = check_cooldown(pred_name)
        if in_cooldown:
            # Delete image - in cooldown period
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            
            log_to_sheets(
                timestamp_human, "SKIPPED", pred_name,
                round(similarity, 4), f"COOLDOWN_{remaining}s",
                request.remote_addr
            )
            
            return jsonify(create_response(
                False, pred_name, similarity, 
                skipped=True, remaining=remaining
            )), 200
        
        # Update last seen
        update_last_seen(pred_name)
        
        # Save image only for recognized faces or Unknown
        safe_pred = safe_name(pred_name)
        final_filename = f"{safe_pred}_{timestamp}.jpg"
        final_path = os.path.join(UPLOAD_FOLDER, final_filename)
        
        cv2.imwrite(final_path, img)
        
        # Delete temporary file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Log result
        recognized = (pred_name != "Unknown")
        status = "RECOGNIZED" if recognized else "UNKNOWN"
        
        log_to_sheets(
            timestamp_human, final_filename, pred_name,
            round(similarity, 4), status,
            request.remote_addr
        )
        
        return jsonify(create_response(recognized, pred_name, similarity)), 200
    
    except Exception as e:
        # Cleanup in case of error
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        
        print(f"❌ Error: {e}")
        return jsonify({
            "status": "error",
            "message": str(e),
            "recognized": False,
            "led": "red"
        }), 500


@app.route("/", methods=["GET"])
def home():
    return "✅ ESP32-CAM Face Recognition Server is running"


@app.route("/stats", methods=["GET"])
def stats():
    """Server statistics"""
    return jsonify({
        "database_size": {k: len(v) for k, v in FACE_DB.items()},
        "total_people": len(FACE_DB),
        "cooldown_active": len(last_seen),
        "google_sheets": USE_GOOGLE_SHEETS
    })


# ===== Main =====
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 ESP32-CAM Face Recognition Server")
    print(f"🧠 Model: {MODEL_NAME}")
    print(f"🎯 Threshold: {SIM_THRESHOLD}")
    print(f"🔁 Flip Input: {FLIP_INPUT}")
    print(f"⏱️ Cooldown: {COOLDOWN_SECONDS}s")
    print(f"📊 Database: {len(FACE_DB)} people")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=True)