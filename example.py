import cv2
import json
import os
import sys
from time import time

print("[INFO] Initializing Skeleton Tracking...")

# Optional: suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# -------------------------------
# MediaPipe Setup
# -------------------------------
USE_MEDIAPIPE = True

try:
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
except ImportError:
    print("[WARN] MediaPipe not available. Using synthetic keypoints.")
    USE_MEDIAPIPE = False
    mp_pose = None
    mp_drawing = None

# -------------------------------
# Video Sources (file first, then webcam)
# -------------------------------
VIDEO_SOURCES = [
    r"C:\Users\jeeva\OneDrive\Documents\cric_prj\videos\sample_cric.mp4",
    0
]

# -------------------------------
# Output Directory
# -------------------------------
keypoints_dir = "keypoints_json"
os.makedirs(keypoints_dir, exist_ok=True)

# -------------------------------
# Open Video Source
# -------------------------------
cap = None

for source in VIDEO_SOURCES:
    test_cap = cv2.VideoCapture(source)
    if test_cap.isOpened():
        cap = test_cap
        print(f"[OK] Video source opened: {source}")
        break
    test_cap.release()

if cap is None:
    print("[ERROR] No video source available")
    sys.exit(0)

# -------------------------------
# Video Properties
# -------------------------------
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"[OK] Resolution: {width}x{height} @ {fps:.1f} FPS")
print(f"[OK] JSON Output Folder: {os.path.abspath(keypoints_dir)}")
print("[INFO] Press 'q' to quit")
print("-" * 60)

# -------------------------------
# Synthetic Keypoints (Fallback)
# -------------------------------
def synthetic_keypoints():
    pts = []
    for i in range(33):
        pts.append({
            "x": 0.5,
            "y": 0.5,
            "z": 0.0,
            "visibility": 0.0
        })
    return pts

# -------------------------------
# Convert MediaPipe Landmarks
# -------------------------------
def landmarks_to_dict(landmarks):
    keypoints = []
    for lm in landmarks:
        keypoints.append({
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(lm.z),
            "visibility": float(lm.visibility)
        })
    return keypoints

# -------------------------------
# Initialize Pose Model
# -------------------------------
pose = None

if USE_MEDIAPIPE:
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

# -------------------------------
# Main Loop
# -------------------------------
frame_count = 0
start_time = time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video")
            break

        frame_h, frame_w = frame.shape[:2]
        results = None
        keypoints = []

        # ---------------------------
        # MediaPipe Processing
        # ---------------------------
        if USE_MEDIAPIPE and pose is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results and results.pose_landmarks:
                keypoints = landmarks_to_dict(results.pose_landmarks.landmark)

                # Draw Skeleton
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )
            else:
                keypoints = synthetic_keypoints()
        else:
            keypoints = synthetic_keypoints()

        # ---------------------------
        # Save JSON
        # ---------------------------
        json_data = {
            "frame": frame_count,
            "timestamp": frame_count / fps,
            "total_keypoints": 33,
            "keypoints": keypoints
        }

        json_path = os.path.join(
            keypoints_dir,
            f"frame_{frame_count:06d}.json"
        )

        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)

        frame_count += 1

        # ---------------------------
        # HUD Overlay
        # ---------------------------
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Skeleton Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] User quit")
            break

        # FPS logging
        if frame_count % 30 == 0:
            elapsed = time() - start_time
            print(f"[INFO] {frame_count} frames | {frame_count/max(1,elapsed):.1f} FPS")

except Exception as e:
    print(f"[ERROR] Runtime error: {e}")

finally:
    cap.release()
    cv2.destroyAllWindows()

    if pose is not None:
        pose.close()

# -------------------------------
# Summary
# -------------------------------
print("\n" + "=" * 60)
print("[OK] SKELETON TRACKING COMPLETE")
print("=" * 60)
print(f"[OK] Total Frames Processed: {frame_count}")
print(f"[OK] JSON Files Created: {frame_count}")
print(f"[OK] Output Folder: {os.path.abspath(keypoints_dir)}")
print("=" * 60)