from flask import Flask, render_template, Response, jsonify, send_from_directory
from flask_httpauth import HTTPBasicAuth
import cv2
import numpy as np
import time
import os
import shutil
import threading

def load_env(filepath=".env"):
    if os.path.exists(filepath):
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_env()

app = Flask(__name__)
auth = HTTPBasicAuth()

users = {
    os.environ.get("FLASK_USER", "admin"): os.environ.get("FLASK_PASSWORD", "password")
}

IMAGES_FOLDER = "images"
VIDEOS_FOLDER = "videos"
LOG_FILE = "detections.log"
MAX_FILES_TO_KEEP = 20  # Keeps only the 20 newest images and 20 newest videos
os.makedirs(IMAGES_FOLDER, exist_ok=True)
os.makedirs(VIDEOS_FOLDER, exist_ok=True)

CLASSES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

TARGET_CLASSES = {
    "person", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat"
}

COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
CONFIDENCE_THRESHOLD = 0.25
NMS_THRESHOLD = 0.50

net = cv2.dnn.readNetFromONNX("yolov8n.onnx")

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

motion_threshold = 3000
avg_frame = None
lock = threading.Lock()
recent_detections = []
detection_counter = 0

ai_frame = None
ai_motion_level = 0
ai_event = threading.Event()

active_boxes = []
last_box_time = 0
trigger_recording = False
current_fps = 0.0

RECORD_DURATION = 15
FPS = 20


def cleanup_old_files(folder, max_keep=MAX_FILES_TO_KEEP):
    """Deletes oldest files in folder so at most `max_keep` files remain."""
    try:
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, f))
        ]
        if len(files) > max_keep:
            files.sort(key=os.path.getmtime)
            for old_file in files[:-max_keep]:
                os.remove(old_file)
    except Exception as e:
        print(f"Cleanup error in {folder}: {e}")


def get_pi_telemetry():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            cpu_temp = round(int(f.read().strip()) / 1000.0, 1)
    except Exception:
        cpu_temp = 0.0

    total, used, free = shutil.disk_usage("/")
    free_gb = round(free / (1024 ** 3), 2)
    disk_pct = round((used / total) * 100, 1)

    mem_pct = 0.0
    try:
        meminfo = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    meminfo[parts[0].strip()] = int(parts[1].strip().split()[0])
        mem_total = meminfo.get("MemTotal", 1)
        mem_avail = meminfo.get("MemAvailable", mem_total)
        mem_pct = round(((mem_total - mem_avail) / mem_total) * 100, 1)
    except Exception:
        pass

    return {
        "cpu_temp": cpu_temp,
        "free_gb": free_gb,
        "disk_pct": disk_pct,
        "mem_pct": mem_pct,
        "fps": round(current_fps, 1)
    }


def detect_motion(frame):
    global avg_frame
    if frame is None:
        return False, 0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if avg_frame is None:
        avg_frame = gray.copy().astype("float")
        return False, 0

    cv2.accumulateWeighted(gray, avg_frame, 0.2)
    diff = cv2.absdiff(gray, cv2.convertScaleAbs(avg_frame))
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    motion_level = cv2.countNonZero(thresh)

    return motion_level > motion_threshold, motion_level


def detect_objects(frame):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward()

    predictions = np.squeeze(outputs).T
    scores = np.max(predictions[:, 4:], axis=1)
    keep = scores > CONFIDENCE_THRESHOLD

    predictions = predictions[keep]
    scores = scores[keep]
    class_ids = np.argmax(predictions[:, 4:], axis=1)

    boxes = []
    for pred in predictions:
        cx, cy, bw, bh = pred[:4]
        x = int((cx - bw / 2) * (w / 640))
        y = int((cy - bh / 2) * (h / 640))
        boxes.append([x, y, int(bw * (w / 640)), int(bh * (h / 640))])

    indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), CONFIDENCE_THRESHOLD, NMS_THRESHOLD)

    detected_labels = []
    detections_data = []

    if len(indices) > 0:
        for i in indices.flatten():
            idx = class_ids[i]
            label = CLASSES[idx]
            if label not in TARGET_CLASSES:
                continue
            conf = float(scores[i])
            detected_labels.append(f"{label} ({conf:.0%})")
            detections_data.append((boxes[i], label, conf, COLORS[idx]))

    return detected_labels, detections_data


def draw_boxes(frame, detections_data):
    annotated = frame.copy()
    for (x, y, bw, bh), label, conf, color in detections_data:
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
        text_y = y - 10 if y - 10 > 10 else y + 20
        cv2.putText(
            annotated,
            f"{label}: {conf:.0%}",
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )
    return annotated


def ai_worker():
    global active_boxes, last_box_time, trigger_recording, detection_counter
    while True:
        ai_event.wait()
        with lock:
            frame_copy = ai_frame.copy() if ai_frame is not None else None
            m_level = ai_motion_level
        ai_event.clear()

        if frame_copy is None:
            continue

        detected_labels, new_boxes = detect_objects(frame_copy)
        if detected_labels:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            file_ts = time.strftime("%Y%m%d_%H%M%S")
            annotated_frame = draw_boxes(frame_copy, new_boxes)

            unique_objects = sorted(set(lbl.split(" ")[0] for lbl in detected_labels))
            clean_names = "_".join(unique_objects)
            summary = ", ".join(detected_labels)
            spoken_phrase = f"{' and '.join(unique_objects)} detected"
            image_file = os.path.join(IMAGES_FOLDER, f"{file_ts}_{clean_names}.jpg")

            cv2.imwrite(image_file, annotated_frame)
            cleanup_old_files(IMAGES_FOLDER, MAX_FILES_TO_KEEP)

            with open(LOG_FILE, "a") as f:
                f.write(f"[{timestamp}] {summary} -> {image_file}\n")

            with lock:
                detection_counter += 1
                active_boxes = new_boxes
                last_box_time = time.time()
                trigger_recording = True
                recent_detections.insert(0, {
                    "id": detection_counter,
                    "time": timestamp,
                    "objects": summary,
                    "spoken": spoken_phrase,
                    "motion_level": m_level,
                    "image": image_file
                })
                del recent_detections[20:]

        time.sleep(0.5)


threading.Thread(target=ai_worker, daemon=True).start()


def record_video(frames, width, height):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    video_file = os.path.join(VIDEOS_FOLDER, f"{timestamp}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_file, fourcc, FPS, (width, height))
    for frame in frames:
        out.write(frame)
    out.release()
    cleanup_old_files(VIDEOS_FOLDER, MAX_FILES_TO_KEEP)



def gen_frames():
    global ai_frame, ai_motion_level, trigger_recording, current_fps
    frame_buffer = []
    recording = False
    frames_needed = RECORD_DURATION * FPS
    fps_counter = 0
    fps_start = time.time()

    while True:
        success, frame = camera.read()
        if not success:
            continue

        fps_counter += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            current_fps = fps_counter / elapsed
            fps_counter = 0
            fps_start = time.time()

        motion_detected, motion_level = detect_motion(frame)
        if motion_detected and not ai_event.is_set():
            with lock:
                ai_frame = frame.copy()
                ai_motion_level = motion_level
            ai_event.set()

        with lock:
            if trigger_recording:
                recording = True
                trigger_recording = False
            boxes_to_draw = list(active_boxes) if (time.time() - last_box_time < 1.5) else []

        display_frame = draw_boxes(frame, boxes_to_draw) if boxes_to_draw else frame

        if recording:
            frame_buffer.append(display_frame)
            if len(frame_buffer) >= frames_needed:
                frames_to_save = list(frame_buffer)
                frame_buffer = []
                recording = False
                threading.Thread(
                    target=record_video,
                    args=(frames_to_save, 640, 480),
                    daemon=True
                ).start()

        ret, buffer = cv2.imencode('.jpg', display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@auth.verify_password
def verify_password(username, password):
    if username in users and users[username] == password:
        return username
    return None


@app.route('/')
@auth.login_required
def index():
    return render_template('index.html')



@app.route('/media/<folder>/<filename>')
@auth.login_required
def serve_media(folder, filename):
    if folder not in ("images", "videos"):
        return "Invalid folder", 404
    return send_from_directory(folder, filename)


@app.route('/recordings')
@auth.login_required
def list_recordings():
    files = sorted(
        [f for f in os.listdir(VIDEOS_FOLDER) if f.endswith((".mp4", ".avi"))],
        reverse=True
    )
    return jsonify(files)


@app.route('/video_feed')
@auth.login_required
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/detections')
@auth.login_required
def get_detections():
    with lock:
        return jsonify(recent_detections)


@app.route('/telemetry')
@auth.login_required
def telemetry():
    return jsonify(get_pi_telemetry())


if __name__ == "__main__":
    cleanup_old_files(IMAGES_FOLDER, MAX_FILES_TO_KEEP)
    cleanup_old_files(VIDEOS_FOLDER, MAX_FILES_TO_KEEP)
    port = int(os.environ.get("FLASK_PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)

