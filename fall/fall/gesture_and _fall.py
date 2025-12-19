import cv2
import mediapipe as mp
import math
import time

# -------------------------------
# 全域變數
# -------------------------------
prev_shoulder_y = None

FALL_SPEED_THRESHOLD = 0.5     # 肩部下降速度
FPS = 30

FALL_DISPLAY_TIME = 2.0
fall_lock_time = 0

LYING_Y_THRESHOLD = 0.3        # 肩部很低 = 躺下
LYING_TIME_THRESHOLD = 1.5     # 持續多久才算躺下
lying_start_time = None

last_status = "SAFE"
action_start_time = time.time()

# -------------------------------
# 手勢（保留）
# -------------------------------
def vector_2d_angle(v1, v2):
    try:
        return math.degrees(math.acos(
            (v1[0]*v2[0] + v1[1]*v2[1]) /
            (((v1[0]**2+v1[1]**2)**0.5) * ((v2[0]**2+v2[1]**2)**0.5))
        ))
    except:
        return 180

def hand_angle(hand_):
    angles = []
    for i in range(5):
        if i == 0:
            angles.append(vector_2d_angle(
                (hand_[0][0]-hand_[2][0], hand_[0][1]-hand_[2][1]),
                (hand_[3][0]-hand_[4][0], hand_[3][1]-hand_[4][1])
            ))
        else:
            angles.append(vector_2d_angle(
                (hand_[0][0]-hand_[4*i+2][0], hand_[0][1]-hand_[4*i+2][1]),
                (hand_[4*i+3][0]-hand_[4*i+4][0], hand_[4*i+3][1]-hand_[4*i+4][1])
            ))
    return angles

def hand_pos(a):
    f1, f2, f3, f4, f5 = a
    if f1<50 and f2>=50 and f3>=50 and f4>=50 and f5>=50: return 'good'
    elif f1>=50 and f2>=50 and f3<50 and f4>=50 and f5>=50: return 'no!'
    elif f1<50 and f2<50 and f3>=50 and f4>=50 and f5<50: return 'ROCK'
    elif f1>=50 and f2>=50 and f3>=50 and f4>=50 and f5>=50: return '0'
    elif f1>=50 and f2<50 and f3>=50 and f4>=50 and f5>=50: return '1(i need water)'
    elif f1>=50 and f2<50 and f3<50 and f4>=50 and f5>=50: return '2(i need help)'
    elif f1>=50 and f2>=50 and f3<50 and f4<50 and f5<50: return 'ok'
    elif f1<50 and f2>=50 and f3<50 and f4<50 and f5<0: return 'ok'
    elif f1>=50 and f2<50 and f3<50 and f4<50 and f5>=50: return '3'
    elif f1>=50 and f2<50 and f3<50 and f4<50 and f5<50: return '4'
    elif f1<50 and f2<50 and f3<50 and f4<50 and f5<50: return '5'
    elif f1<50 and f2>=50 and f3>=50 and f4>=50 and f5<50: return '6'
    elif f1<50 and f2<50 and f3>=50 and f4>=50 and f5>=50: return '7'
    elif f1<50 and f2<50 and f3<50 and f4>=50 and f5>=50: return '8'
    elif f1<50 and f2<50 and f3<50 and f4<50 and f5>=50: return '9'
    else: return ''

# -------------------------------
# 取得肩部 Y（抗遮擋）
# -------------------------------
def get_shoulder_y(lm, vis_th=0.5):
    ls = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    rs = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]

    ls_ok = ls.visibility > vis_th
    rs_ok = rs.visibility > vis_th

    if ls_ok and rs_ok:
        return (ls.y + rs.y) / 2
    elif ls_ok:
        return ls.y
    elif rs_ok:
        return rs.y
    else:
        return None

# -------------------------------
# Mediapipe 初始化
# -------------------------------
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose

cap = cv2.VideoCapture(0)
fontFace = cv2.FONT_HERSHEY_SIMPLEX
lineType = cv2.LINE_AA
gesture = "None"
with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands, \
     mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

    while True:
        ret, img = cap.read()
        if not ret:
            break

        img = cv2.resize(img, (1280, 840))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results_hands = hands.process(img_rgb)
        results_pose = pose.process(img_rgb)

        # ================= 手勢 =================
        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                finger_points = [(pt.x * 540, pt.y * 310)
                                 for pt in hand_landmarks.landmark]
                gesture = hand_pos(hand_angle(finger_points))
                mp_drawing.draw_landmarks(
                    img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # ================= 人體 =================
        current_status = "SAFE"

        if results_pose.pose_landmarks:
            lm = results_pose.pose_landmarks.landmark
            shoulder_y = get_shoulder_y(lm)

            if shoulder_y is None:
                prev_shoulder_y = None
                lying_start_time = None
            else:
                # ---------- 跌倒判斷 ----------
                if prev_shoulder_y is not None:
                    dy = shoulder_y - prev_shoulder_y
                    fall_speed = dy * FPS

                    if fall_speed > FALL_SPEED_THRESHOLD and shoulder_y > 0.4:
                        fall_lock_time = time.time()

                prev_shoulder_y = shoulder_y

                # ---------- 躺下判斷 ----------
                if shoulder_y > LYING_Y_THRESHOLD:
                    if lying_start_time is None:
                        lying_start_time = time.time()
                else:
                    lying_start_time = None

                # ---------- 狀態 ----------
                if (time.time() - fall_lock_time) < FALL_DISPLAY_TIME:
                    current_status = "FALL DETECTED"
                elif lying_start_time and (time.time() - lying_start_time) > LYING_TIME_THRESHOLD:
                    current_status = "LYING"

            mp_drawing.draw_landmarks(
                img, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # ================= 狀態計時 =================
        if current_status != last_status:
            action_start_time = time.time()
            last_status = current_status

        status_seconds = int(time.time() - action_start_time)

        # ================= 顯示 =================
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (450, 130), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

        cv2.putText(img, f"Gesture: {gesture}", (20, 50),
                    fontFace, 1.2, (255,255,255), 3, lineType)
        if current_status == "SAFE":
            color_1 = (0,255,0)
        elif current_status == "LYING":
            color_1 = (255,0,0)
        else:
            color_1 = (0,0,255)

        cv2.putText(img,
                    f"Status: {current_status} ({status_seconds}s)",
                    (20, 100),
                    fontFace, 1.2, color_1,
                    3, lineType)

        cv2.imshow("Pose + Hand System", img)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
