import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import os

import sounddevice as sd
from scipy.io import wavfile
from pydub import AudioSegment


# ================= SETTINGS =================

EAR_THRESHOLD = 0.24
EAR_CONSEC_FRAMES = 15

ALARM_SOUND_PATH = "alert.mp3"

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]

# ============================================


_SAMPLE_RATE = None
_ALERT_DATA = None


# ---------------- AUDIO ----------------

def init_audio():

    global _SAMPLE_RATE, _ALERT_DATA

    if not os.path.exists(ALARM_SOUND_PATH):

        print("Alert sound file not found")

        return


    ext = os.path.splitext(ALARM_SOUND_PATH)[1].lower()


    try:

        # WAV support
        if ext == ".wav":

            sr, data = wavfile.read(ALARM_SOUND_PATH)

            data = data.astype(np.float32)

            if data.max() > 1:

                data = data / np.max(np.abs(data))


            _SAMPLE_RATE = sr

            _ALERT_DATA = data


        # MP3 support
        else:

            audio = AudioSegment.from_file(ALARM_SOUND_PATH)

            samples = np.array(audio.get_array_of_samples())


            if audio.channels == 2:

                samples = samples.reshape((-1, 2))


            _ALERT_DATA = samples.astype(np.float32) / (2**15)

            _SAMPLE_RATE = audio.frame_rate


        print("Audio loaded successfully")


    except Exception as e:

        print("Audio error:", e)



def play_alert():

    if _ALERT_DATA is not None:

        sd.stop()

        sd.play(_ALERT_DATA, _SAMPLE_RATE, blocking=False)



# ---------------- EAR CALCULATION ----------------

def euclidean(a, b):

    return np.linalg.norm(np.array(a) - np.array(b))



def eye_aspect_ratio(landmarks, idxs, w, h):

    points = [(landmarks[i].x * w, landmarks[i].y * h) for i in idxs]


    A = euclidean(points[1], points[5])

    B = euclidean(points[2], points[4])

    C = euclidean(points[0], points[3])


    if C == 0:

        return 0


    return (A + B) / (2.0 * C)



# ---------------- MAIN ----------------

def main():

    init_audio()


    mp_face_mesh = mp.solutions.face_mesh


    face_mesh = mp_face_mesh.FaceMesh(

        max_num_faces=1,

        refine_landmarks=True,

        min_detection_confidence=0.5,

        min_tracking_confidence=0.5

    )


    cap = cv2.VideoCapture(0)


    if not cap.isOpened():

        print("Camera not accessible")

        return


    counter = 0

    alarm_on = False

    prev_time = 0


    print("Press Q to quit")


    while True:

        ret, frame = cap.read()


        if not ret:

            break


        h, w = frame.shape[:2]


        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


        results = face_mesh.process(rgb)


        if results.multi_face_landmarks:


            lm = results.multi_face_landmarks[0].landmark


            left_ear = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)

            right_ear = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)


            ear = (left_ear + right_ear) / 2


            # check drowsiness
            if ear < EAR_THRESHOLD:


                counter += 1


                if counter >= EAR_CONSEC_FRAMES:


                    cv2.putText(

                        frame,

                        "DROWSINESS ALERT!",

                        (50, 80),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        1.2,

                        (0, 0, 255),

                        3

                    )


                    if not alarm_on:


                        alarm_on = True


                        threading.Thread(

                            target=play_alert,

                            daemon=True

                        ).start()


            else:


                counter = 0


                alarm_on = False



            cv2.putText(

                frame,

                f"EAR: {ear:.2f}",

                (20, h - 20),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255, 255, 255),

                2

            )


        else:


            counter = 0


            alarm_on = False


            cv2.putText(

                frame,

                "Face not detected",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 255, 255),

                2

            )


        # FPS display
        current_time = time.time()


        fps = int(1 / (current_time - prev_time)) if prev_time else 0


        prev_time = current_time


        cv2.putText(

            frame,

            f"FPS: {fps}",

            (w - 120, 30),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 0),

            2

        )


        cv2.imshow("Drowsiness Detection", frame)


        key = cv2.waitKey(1) & 0xFF


        if key == 27 or key == ord('q'):

            break


    cap.release()

    face_mesh.close()

    cv2.destroyAllWindows()

    sd.stop()



# ---------------- RUN ----------------

if __name__ == "__main__":

    main()