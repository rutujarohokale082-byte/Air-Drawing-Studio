
import cv2
import mediapipe as mp
import time
import numpy as np

MODEL_PATH = "models/hand_landmarker.task"

# ---------------- CONFIGURATION ----------------

SMOOTHING = 0.35
STABLE_FRAMES = 6
MIN_HANDEDNESS_CONFIDENCE = 0.5
GESTURE_COOLDOWN = 1.0

# ---------------- HAND CONNECTIONS ----------------

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ---------------- MEDIAPIPE SETUP ----------------

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened!")
    detector.close()
    exit()

# ---------------- DRAWING VARIABLES ----------------

drawing_layer = None
previous_point = None
smoothed_point = None
video_writer = None

palette_colors = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255)
]

color_names = ["RED", "GREEN", "BLUE", "YELLOW"]

current_color_index = 0
draw_color = palette_colors[current_color_index]
current_color = color_names[current_color_index]

# ---------------- GESTURE STABILISATION ----------------

candidate_gesture = None
candidate_count = 0
stable_gesture = "WAITING"

last_triggered_gesture = None
last_color_change_time = 0

# ---------------- MAIN LOOP ----------------

while True:

    success, frame = cap.read()

    if not success:
        print("Could not read camera frame!")
        break

    # Mirror the camera.
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # Create a transparent drawing layer.
    if drawing_layer is None:
        drawing_layer = np.zeros((h, w, 3), dtype=np.uint8)

    # ---------------- MEDIAPIPE DETECTION ----------------

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = time.monotonic_ns() // 1_000_000

    result = detector.detect_for_video(mp_image, timestamp_ms)

    raw_gesture = "NO HAND"
    points = None
    index_tip = None

    # ---------------- HAND DETECTION ----------------

    if result.hand_landmarks:

        hand_landmarks = result.hand_landmarks[0]

        hand_confidence = 1.0

        if result.handedness and result.handedness[0]:
            hand_confidence = result.handedness[0][0].score

        if hand_confidence >= MIN_HANDEDNESS_CONFIDENCE:

            points = []

            for landmark in hand_landmarks:
                cx = int(landmark.x * w)
                cy = int(landmark.y * h)
                points.append((cx, cy))

            # Draw hand skeleton.
            for start, end in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

            # Draw hand landmarks.
            for point in points:
                cv2.circle(
                    frame,
                    point,
                    5,
                    (0, 255, 0),
                    -1
                )

            index_tip = points[8]

            # Check finger positions.
            index_up = points[8][1] < points[6][1]
            middle_up = points[12][1] < points[10][1]
            ring_up = points[16][1] < points[14][1]
            pinky_up = points[20][1] < points[18][1]

            # Check whether thumb is extended.
            thumb_distance = np.linalg.norm(
                np.array(points[4]) - np.array(points[5])
            )

            palm_width = np.linalg.norm(
                np.array(points[5]) - np.array(points[17])
            )

            thumb_up = thumb_distance > 0.4 * palm_width

            # Identify gestures.
            if (
                index_up and middle_up
                and ring_up and pinky_up and thumb_up
            ):

                raw_gesture = "PAUSE DRAWING"

            elif index_up and middle_up:

                raw_gesture = "CHANGE COLOR"

            elif (
                not index_up and not middle_up
                and not ring_up and not pinky_up
            ):

                raw_gesture = "ERASE"

            elif index_up and not middle_up:

                raw_gesture = "DRAW"

            else:

                raw_gesture = "NO GESTURE"

        else:

            raw_gesture = "LOW CONFIDENCE"

    # ---------------- GESTURE DEBOUNCING ----------------

    if raw_gesture == candidate_gesture:
        candidate_count += 1

    else:
        candidate_gesture = raw_gesture
        candidate_count = 1

    if candidate_count >= STABLE_FRAMES:
        stable_gesture = candidate_gesture

    gesture_confirmed = (
        raw_gesture == stable_gesture
        and candidate_count >= STABLE_FRAMES
    )

    # ---------------- GESTURE ACTIONS ----------------

    if gesture_confirmed:

        # Peace sign: Change colour.
        if stable_gesture == "CHANGE COLOR":

            current_time = time.time()

            if (
                last_triggered_gesture != "CHANGE COLOR"
                and current_time - last_color_change_time >= GESTURE_COOLDOWN
            ):

                current_color_index = (
                    current_color_index + 1
                ) % len(palette_colors)

                draw_color = palette_colors[current_color_index]
                current_color = color_names[current_color_index]

                last_color_change_time = current_time

                print("Colour changed to:", current_color)

        # Fist: Erase all drawing.
        elif stable_gesture == "ERASE":

            if last_triggered_gesture != "ERASE":

                drawing_layer[:] = 0

                previous_point = None
                smoothed_point = None

                print("Drawing erased using fist gesture!")

        # Open palm: Pause drawing.
        elif stable_gesture == "PAUSE DRAWING":

            if last_triggered_gesture != "PAUSE DRAWING":
                print("Drawing paused using open palm!")

        last_triggered_gesture = stable_gesture

    # ---------------- DRAWING ON LIVE CAMERA ----------------

    if gesture_confirmed and stable_gesture == "DRAW":

        if index_tip is not None:

            if smoothed_point is None:
                smoothed_point = index_tip

            else:

                smooth_x = int(
                    SMOOTHING * index_tip[0]
                    + (1 - SMOOTHING) * smoothed_point[0]
                )

                smooth_y = int(
                    SMOOTHING * index_tip[1]
                    + (1 - SMOOTHING) * smoothed_point[1]
                )

                smoothed_point = (smooth_x, smooth_y)

            if previous_point is not None:

                cv2.line(
                    drawing_layer,
                    previous_point,
                    smoothed_point,
                    draw_color,
                    8
                )

            cv2.circle(
                drawing_layer,
                smoothed_point,
                4,
                draw_color,
                -1
            )

            previous_point = smoothed_point

    else:

        previous_point = None
        smoothed_point = None

    # ---------------- COMBINE CAMERA AND DRAWING ----------------

    output_frame = frame.copy()

    drawing_mask = cv2.cvtColor(
        drawing_layer,
        cv2.COLOR_BGR2GRAY
    )

    _, drawing_mask = cv2.threshold(
        drawing_mask,
        1,
        255,
        cv2.THRESH_BINARY
    )

    output_frame[drawing_mask > 0] = drawing_layer[drawing_mask > 0]

    # ---------------- CAMERA STATUS ----------------

    if points is not None:

        cv2.circle(
            output_frame,
            index_tip,
            12,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            output_frame,
            "HAND DETECTED",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            output_frame,
            "NO RELIABLE HAND",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # ---------------- GESTURE STATUS ----------------

    if gesture_confirmed:
        display_gesture = stable_gesture
        status_color = (0, 255, 0)

    else:
        display_gesture = "CHECKING GESTURE..."
        status_color = (0, 255, 255)

    cv2.putText(
        output_frame,
        display_gesture,
        (25, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2
    )

    cv2.putText(
        output_frame,
        "CURRENT COLOR: " + current_color,
        (25, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        draw_color,
        2
    )

    # ---------------- COLOR PALETTE ----------------

    panel_x = w - 220

    cv2.rectangle(
        output_frame,
        (panel_x, 15),
        (w - 15, 75),
        (40, 40, 40),
        -1
    )

    cv2.putText(
        output_frame,
        "COLOR PALETTE",
        (panel_x + 10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    for i, color in enumerate(palette_colors):

        x = panel_x + 15 + i * 48
        y = 45

        cv2.rectangle(
            output_frame,
            (x, y),
            (x + 30, y + 18),
            color,
            -1
        )

        if i == current_color_index:

            cv2.rectangle(
                output_frame,
                (x - 3, y - 3),
                (x + 33, y + 21),
                (255, 255, 255),
                2
            )

    # ---------------- INSTRUCTIONS ----------------

    cv2.rectangle(
        output_frame,
        (0, h - 65),
        (w, h),
        (35, 35, 35),
        -1
    )

    cv2.putText(
        output_frame,
        "INDEX: DRAW | PEACE: COLOR | FIST: ERASE | PALM: PAUSE",
        (20, h - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.putText(
        output_frame,
        "1-4: COLOR | S: SAVE | R: RECORD | C: CLEAR | Q: QUIT",
        (20, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 200, 200),
        1
    )

    if video_writer is not None:

        cv2.putText(
            output_frame,
            "RECORDING...",
            (25, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # ---------------- SHOW ONE WINDOW ----------------

    cv2.imshow("AIR DRAWING STUDIO", output_frame)

    # ---------------- RECORDING ----------------

    if video_writer is not None:
        video_writer.write(output_frame)

    # ---------------- KEYBOARD CONTROLS ----------------

    key = cv2.waitKey(1) & 0xFF

    # Change colour using number keys.
    if key in [ord('1'), ord('2'), ord('3'), ord('4')]:

        current_color_index = key - ord('1')

        draw_color = palette_colors[current_color_index]
        current_color = color_names[current_color_index]

        previous_point = None
        smoothed_point = None

    # Save the complete camera image with drawing.
    if key == ord('s'):

        saved = cv2.imwrite("drawing.png", output_frame)

        if saved:
            print("Image saved successfully as drawing.png!")

        else:
            print("Could not save image!")

    # Start or stop recording.
    if key == ord('r'):

        if video_writer is None:

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')

            video_writer = cv2.VideoWriter(
                "drawing_video.mp4",
                fourcc,
                20.0,
                (w, h)
            )

            if video_writer.isOpened():
                print("Video recording started!")

            else:
                print("Could not start video recording!")
                video_writer.release()
                video_writer = None

        else:

            video_writer.release()
            video_writer = None

            print("Video saved as drawing_video.mp4!")

    # Clear drawing.
    if key == ord('c'):

        drawing_layer[:] = 0

        previous_point = None
        smoothed_point = None

        print("Drawing cleared!")

    # Quit.
    if key == ord('q'):
        break

# ---------------- CLEANUP ----------------

if video_writer is not None:
    video_writer.release()
    print("Video saved as drawing_video.mp4!")

cap.release()
cv2.destroyAllWindows()
detector.close()
