import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time

VISUAL_WIDTH = 900
VISUAL_HEIGHT = 650
SMOOTHING_WINDOW = 5
DEFAULT_REPS_PER_SET = 8
DEFAULT_MIN_ANGLE = 35.0
DEFAULT_MAX_ANGLE = 170.0

mp_pose = mp.solutions.pose

def angle_between_three_points(a, b, c):
    a = np.array(a); b = np.array(b); c = np.array(c)
    ba = a - b; bc = c - b
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))

def draw_meter(frame, percent, x, y, w, h, label="ROM"):
    cv2.rectangle(frame, (x, y), (x+w, y+h), (200,200,200), 2)
    fill_h = int((percent/100) * h)
    cv2.rectangle(frame, (x+2, y+h-fill_h+2), (x+w-2, y+h-2), (50,180,50), -1)
    cv2.putText(frame, f"{label}: {percent:.0f}%", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240,240,240), 2)

def draw_text_block(frame, lines, x, y, line_height=24):
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x, y + i*line_height),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230,230,230), 2)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, VISUAL_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VISUAL_HEIGHT)

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    angle_buffer = deque(maxlen=SMOOTHING_WINDOW)
    percent_history = deque(maxlen=6)

    reps = 0
    sets = 0
    reps_target = DEFAULT_REPS_PER_SET

    state = "down"
    calibrating = False
    calib_min = DEFAULT_MIN_ANGLE
    calib_max = DEFAULT_MAX_ANGLE
    calib_seen_min = 180.0
    calib_seen_max = 0.0
    calib_start_time = None

    instructions = [
        "Controls: c=calibrate  r=reset  +/- = reps per set  q=quit",
        "Calibration: curl naturally for 5 seconds.",
        "Full up+down = 1 rep."
    ]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        h, w = frame.shape[:2]

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            left_vis = lm[mp_pose.PoseLandmark.LEFT_ELBOW].visibility
            right_vis = lm[mp_pose.PoseLandmark.RIGHT_ELBOW].visibility
            use_right = right_vis >= left_vis

            if use_right:
                shoulder = (lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w,
                            lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h)
                elbow = (lm[mp_pose.PoseLandmark.RIGHT_ELBOW].x * w,
                         lm[mp_pose.PoseLandmark.RIGHT_ELBOW].y * h)
                wrist = (lm[mp_pose.PoseLandmark.RIGHT_WRIST].x * w,
                         lm[mp_pose.PoseLandmark.RIGHT_WRIST].y * h)
                side_text = "Right arm"
            else:
                shoulder = (lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x * w,
                            lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y * h)
                elbow = (lm[mp_pose.PoseLandmark.LEFT_ELBOW].x * w,
                         lm[mp_pose.PoseLandmark.LEFT_ELBOW].y * h)
                wrist = (lm[mp_pose.PoseLandmark.LEFT_WRIST].x * w,
                         lm[mp_pose.PoseLandmark.LEFT_WRIST].y * h)
                side_text = "Left arm"

            angle = angle_between_three_points(shoulder, elbow, wrist)
            angle_buffer.append(angle)
            smooth_angle = float(np.mean(angle_buffer))

            if calibrating:
                calib_seen_min = min(calib_seen_min, smooth_angle)
                calib_seen_max = max(calib_seen_max, smooth_angle)

            denom = (calib_max - calib_min) if (calib_max - calib_min) != 0 else 1
            percent = 100 * (calib_max - smooth_angle) / denom
            percent = np.clip(percent, 0, 100)
            percent_history.append(percent)
            percent_s = float(np.mean(percent_history))

            up_th = 70
            down_th = 20

            if state == "down":
                if percent_s >= up_th:
                    state = "up"
            elif state == "up":
                if percent_s <= down_th:
                    reps += 1
                    state = "down"
                    if reps >= reps_target:
                        sets += 1
                        reps = 0

            cv2.circle(frame, (int(shoulder[0]), int(shoulder[1])), 6, (100,200,255), -1)
            cv2.circle(frame, (int(elbow[0]), int(elbow[1])), 6, (100,200,255), -1)
            cv2.circle(frame, (int(wrist[0]), int(wrist[1])), 6, (100,200,255), -1)
            cv2.line(frame, (int(shoulder[0]), int(shoulder[1])), (int(elbow[0]), int(elbow[1])), (200,100,100), 3)
            cv2.line(frame, (int(elbow[0]), int(elbow[1])), (int(wrist[0]), int(wrist[1])), (200,100,100), 3)

            cv2.putText(frame, f"{side_text} | angle: {smooth_angle:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)
            draw_meter(frame, percent_s, w-140, 80, 50, 300)

        else:
            cv2.putText(frame, "No person detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        lines = [
            f"Reps: {reps} / {reps_target}",
            f"Sets: {sets}",
            f"State: {state}",
            f"Calibrating: {'YES' if calibrating else 'NO'}"
        ]
        draw_text_block(frame, lines, 10, h-110)
        draw_text_block(frame, instructions, 10, 60, line_height=20)

        if calibrating:
            elapsed = time.time() - calib_start_time
            cv2.putText(frame, f"Calibrating... {elapsed:.1f}s", (10, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            if elapsed >= 5:
                if calib_seen_min < calib_seen_max:
                    calib_min = calib_seen_min
                    calib_max = calib_seen_max
                else:
                    calib_min = DEFAULT_MIN_ANGLE
                    calib_max = DEFAULT_MAX_ANGLE
                calibrating = False

        cv2.putText(frame, f"min={calib_min:.1f} max={calib_max:.1f}", (10, h-140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        cv2.imshow("Bicep Curl Tracker", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            calibrating = not calibrating
            if calibrating:
                calib_seen_min = 180.0
                calib_seen_max = 0.0
                calib_start_time = time.time()
        elif key == ord('r'):
            reps = 0; sets = 0
        elif key == ord('+') or key == ord('='):
            reps_target += 1
        elif key == ord('-') and reps_target > 1:
            reps_target -= 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
