import cv2
import numpy as np
import time
from ultralytics import YOLO
import pyttsx3

# ------------------- VOICE SETUP -------------------
engine = pyttsx3.init()
engine.setProperty('rate', 160)

last_voice_time = 0
last_color = ""
last_count = ""

def speak(text):
    global last_voice_time
    if time.time() - last_voice_time < 2:
        return
    engine.say(text)
    engine.runAndWait()
    last_voice_time = time.time()

# ------------------- YOLO -------------------
model = YOLO("yolov8n.pt")

# ------------------- TRAFFIC LIGHT COLOR -------------------
def detect_traffic_light_color(frame, box):
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return "UNKNOWN"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0,120,120), (10,255,255))
    red2 = cv2.inRange(hsv, (160,120,120), (179,255,255))
    yellow = cv2.inRange(hsv, (15,120,120), (35,255,255))
    green = cv2.inRange(hsv, (35,80,80), (95,255,255))

    r = cv2.countNonZero(red1) + cv2.countNonZero(red2)
    y = cv2.countNonZero(yellow)
    g = cv2.countNonZero(green)

    if max(r,y,g) == 0:
        return "UNKNOWN"
    if r > y and r > g:
        return "RED"
    if y > r and y > g:
        return "YELLOW"
    return "GREEN"

# ------------------- COUNTDOWN -------------------
def detect_countdown(frame, box):
    x1, y1, x2, y2 = box
    roi = frame[y1:y2+50, x1:x2]

    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        digit = gray[y:y+h, x:x+w]

        if digit.size == 0:
            continue

        digit = cv2.resize(digit, (28,28))
        avg = np.mean(digit)

        if avg < 100:
            return "3"
        elif avg < 130:
            return "2"
        elif avg < 160:
            return "1"

    return None

# ------------------- NIGHT BLINDNESS ASSIST -------------------
def voice_assist(frame, boxes):
    global last_color, last_count

    for (x1,y1,x2,y2,label) in boxes:
        if label == "traffic light":

            color = detect_traffic_light_color(frame, (x1,y1,x2,y2))

            if color != last_color:
                if color == "RED":
                    speak("Stop")
                elif color == "YELLOW":
                    speak("Get ready")
                elif color == "GREEN":
                    speak("Go")
                last_color = color

            count = detect_countdown(frame, (x1,y1,x2,y2))

            if count and count != last_count:
                speak(count)
                if count == "1":
                    speak("Go")
                last_count = count

# ------------------- LANE DETECTION -------------------
def lane_detection(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    edges = cv2.Canny(blur,50,150)

    h, w = frame.shape[:2]
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0,h),
        (w,h),
        (w,int(h*0.6)),
        (0,int(h*0.6))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    cropped = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(cropped,1,np.pi/180,50,minLineLength=50,maxLineGap=50)

    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0]:
            cv2.line(frame,(x1,y1),(x2,y2),(0,255,0),3)

    return frame

# ------------------- POTHOLE DETECTION -------------------
def detect_potholes(frame):
    h, w = frame.shape[:2]

    # ONLY center region (important)
    roi = frame[int(h*0.6):h, int(w*0.3):int(w*0.7)]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 3
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # tighter range
        if area < 800 or area > 4000:
            continue

        x, y, w1, h1 = cv2.boundingRect(cnt)

        # ignore edges (major fix)
        if x < 20 or x+w1 > (w*0.4):
            continue

        patch = gray[y:y+h1, x:x+w1]

        if patch.size == 0:
            continue

        variance = np.var(patch)
        mean = np.mean(patch)

        # combined filter (key)
        if variance < 120 or mean > 170:
            continue

        # map back to full frame
        x_global = x + int(w*0.3)
        y_global = y + int(h*0.6)

        cv2.rectangle(frame,
                      (x_global, y_global),
                      (x_global+w1, y_global+h1),
                      (0,0,255), 2)

        cv2.putText(frame, "POTHOLE",
                    (x_global, y_global-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    return frame
# ------------------- MAIN -------------------
video_path = "road_video.mp4"  # change if needed

cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # night enhancement
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0).apply(l)
    frame = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)

    # YOLO detection
    results = model(frame)

    boxes = []

    for r in results:
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            boxes.append((x1,y1,x2,y2,label))

            cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
            cv2.putText(frame,label,(x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

    # modules
    frame = lane_detection(frame)
    frame = detect_potholes(frame)
    voice_assist(frame, boxes)

    cv2.imshow("ADAS", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()