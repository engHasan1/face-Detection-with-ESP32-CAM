# Face Detection and Recognition System

This project implements a complete face detection and recognition system using ESP32-CAM, Python, and DeepFace. The system can detect faces, recognize individuals, and log attendance data to Google Sheets.

## Features

- Real-time face detection using ESP32-CAM
- Face recognition with DeepFace and ArcFace model
- Attendance logging to Google Sheets
- Web dashboard for viewing attendance records
- Motion detection triggering
- LED indicators for recognition status

## Components

### Hardware
- ESP32-CAM module
- PIR motion sensor
- Green and red LEDs
- Jumper wires

### Software
- Python scripts for face database creation and recognition
- Flask server for handling ESP32-CAM requests
- Arduino sketch for ESP32-CAM
- HTML dashboard for attendance visualization
- Google Sheets integration

## Setup Instructions

### 1. ESP32-CAM Setup
1. Install the Arduino sketch on your ESP32-CAM
2. Update WiFi credentials in the sketch
3. Update the server IP address in the sketch
4. Connect the PIR sensor and LEDs according to the pin definitions

### 2. Server Setup
1. Install required Python packages:
   ```
   pip install opencv-python deepface flask gspread google-auth
   ```
2. Set up Google Sheets API and place the service account JSON file as `service_account.json`
3. Run the server:
   ```
   python server_recognize.py
   ```

### 3. Face Database Creation
1. Add face images for each person using:
   ```
   python adder.py
   ```
2. Build the face database:
   ```
   python build_face_db_from_dataset.py
   ```

### 4. Live Recognition
Run live recognition from the database:
```
python recognize_live_from_db.py
```

## Files Description

- `adder.py`: Script to collect face images for database creation
- `build_face_db_from_dataset.py`: Creates face embeddings database from collected images
- `recognize_live_from_db.py`: Performs live face recognition from webcam
- `server_recognize.py`: Flask server that handles requests from ESP32-CAM
- `sketch_dec15a.ino`: Arduino sketch for ESP32-CAM
- `index.html`: Dashboard for viewing attendance records
- `service_account.json`: Google Sheets API credentials

## How It Works

1. ESP32-CAM detects motion using the PIR sensor
2. When motion is detected, the camera captures an image
3. The image is sent to the Flask server
4. Server processes the image using DeepFace for face recognition
5. If a face is recognized, the result is logged to Google Sheets
6. LEDs indicate recognition success (green) or failure (red)
7. Attendance records can be viewed through the HTML dashboard

## License

Copyright 2025 Ismail Yahya and Hassan ElRECEB

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## Authors

- Ismail Yahya
- Hassan ElRECEB