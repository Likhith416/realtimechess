import cv2
import numpy as np

# ==============================
# CONFIG
# ==============================
CAMERA_INDEX = 0
BOARD_SIZE_PX = 480       # resolution of warped board
FLIP_HORIZONTAL = True    # mirror effect
CHANGE_THRESHOLD = 20.0   # sensitivity for detecting square change (tweak if needed)
# ==============================

# ---- global state for mouse + board tracking ----
clicked_points = []        # list of (x, y) clicks in camera image
calibrated = False
persp_M = None             # perspective transform matrix

prev_board_gray = None     # previous warped board (grayscale)
last_changed_squares = []  # list of (row, col) that changed in last capture


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points as: top-left, top-right, bottom-right, bottom-left
    """
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    return np.array([tl, tr, br, bl], dtype="float32")


def draw_chess_grid_full(img: np.ndarray):
    """
    Draw an 8x8 grid over the entire (square) image.
    """
    h, w = img.shape[:2]
    square_w = w // 8
    square_h = h // 8

    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 255, 0), 2)

    for i in range(1, 8):
        x = i * square_w
        cv2.line(img, (x, 0), (x, h), (0, 255, 0), 1)

    for j in range(1, 8):
        y = j * square_h
        cv2.line(img, (0, y), (w, y), (0, 255, 0), 1)

    return img


def highlight_changed_squares(img: np.ndarray, changed_squares):
    """
    Draw red boxes around the squares that changed.
    changed_squares: list of (row, col) with row, col in [0..7]
    """
    if not changed_squares:
        return img

    h, w = img.shape[:2]
    square_w = w // 8
    square_h = h // 8

    for (r, c) in changed_squares:
        y0 = r * square_h
        y1 = (r + 1) * square_h
        x0 = c * square_w
        x1 = (c + 1) * square_w
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), 2)

    return img


def detect_square_changes(prev_gray: np.ndarray,
                          curr_gray: np.ndarray,
                          threshold: float = CHANGE_THRESHOLD):
    """
    Compare previous and current warped board images (grayscale).
    Returns list of (row, col) squares that changed.
    """
    h, w = prev_gray.shape
    square_w = w // 8
    square_h = h // 8

    changed = []

    for r in range(8):
        for c in range(8):
            y0 = r * square_h
            y1 = (r + 1) * square_h
            x0 = c * square_w
            x1 = (c + 1) * square_w

            patch_prev = prev_gray[y0:y1, x0:x1]
            patch_curr = curr_gray[y0:y1, x0:x1]

            diff = cv2.absdiff(patch_prev, patch_curr)
            mean_diff = float(diff.mean())

            if mean_diff > threshold:
                changed.append(((r, c), mean_diff))

    # sort by strength of change, strongest first
    changed.sort(key=lambda x: x[1], reverse=True)
    changed_squares = [pos for (pos, score) in changed]

    return changed_squares


def mouse_callback(event, x, y, flags, param):
    global clicked_points, calibrated, persp_M

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < 4:
            clicked_points.append((x, y))
            calibrated = False   # will recompute when we have 4


def main():
    global clicked_points, calibrated, persp_M
    global prev_board_gray, last_changed_squares

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    window_name = "Camera - Click 4 Board Corners / Press 'c' to capture move"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("Instructions:")
    print(" 1) Put the board on the table and keep camera fixed.")
    print(" 2) Click the 4 corners of the BOARD in the camera window.")
    print(" 3) After calibration, make a move on the physical board.")
    print(" 4) Press 'c' to capture and detect changed squares.")
    print("    - First 'c' just stores a baseline.")
    print(" 5) Press 'r' to recalibrate points, 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        if FLIP_HORIZONTAL:
            frame = cv2.flip(frame, 1)

        display = frame.copy()

        # draw clicked calibration points
        for i, (px, py) in enumerate(clicked_points):
            cv2.circle(display, (px, py), 5, (0, 0, 255), -1)
            cv2.putText(display, str(i + 1), (px + 5, py - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        if len(clicked_points) >= 2:
            cv2.polylines(display,
                          [np.array(clicked_points, dtype=np.int32)],
                          isClosed=False,
                          color=(0, 255, 255),
                          thickness=1)

        # compute perspective transform once we have 4 points
        if len(clicked_points) == 4 and not calibrated:
            src = order_points(np.array(clicked_points, dtype=np.float32))
            dst = np.array([
                [0, 0],
                [BOARD_SIZE_PX - 1, 0],
                [BOARD_SIZE_PX - 1, BOARD_SIZE_PX - 1],
                [0, BOARD_SIZE_PX - 1]
            ], dtype=np.float32)
            persp_M = cv2.getPerspectiveTransform(src, dst)
            calibrated = True
            prev_board_gray = None
            last_changed_squares = []
            print("Calibrated perspective transform. Ready to capture baseline with 'c'.")

        warped_board = None
        warped_gray = None

        if calibrated and persp_M is not None:
            warped_board = cv2.warpPerspective(frame, persp_M,
                                               (BOARD_SIZE_PX, BOARD_SIZE_PX))
            warped_gray = cv2.cvtColor(warped_board, cv2.COLOR_BGR2GRAY)

            # draw grid + highlight last changed squares
            warped_board = draw_chess_grid_full(warped_board)
            warped_board = highlight_changed_squares(warped_board, last_changed_squares)
            cv2.imshow("Board Top-Down with Grid", warped_board)

        # status text
        if len(clicked_points) < 4:
            text = "Click 4 board corners"
        elif prev_board_gray is None:
            text = "Press 'c' to store baseline"
        else:
            text = "Make a move, then press 'c'"

        cv2.putText(display, text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            # reset calibration
            clicked_points = []
            calibrated = False
            persp_M = None
            prev_board_gray = None
            last_changed_squares = []
            print("Calibration reset.")

        elif key == ord('c'):
            if not calibrated or warped_gray is None:
                print("Not calibrated yet.")
                continue

            if prev_board_gray is None:
                prev_board_gray = warped_gray.copy()
                last_changed_squares = []
                print("Baseline board stored. Now make a move and press 'c' again.")
            else:
                changed = detect_square_changes(prev_board_gray, warped_gray)
                prev_board_gray = warped_gray.copy()

                # keep at most a few strongest changes
                max_to_show = 6
                last_changed_squares = [pos for pos in changed[:max_to_show]]

                print("Changed squares (row, col from top-left = (0,0)):")
                print(last_changed_squares)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
