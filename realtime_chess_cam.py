import cv2
import numpy as np

# ==============================
# CONFIG
# ==============================
CAMERA_INDEX = 0
BOARD_SIZE_PX = 480       # resolution of warped board
FLIP_HORIZONTAL = True    # mirror effect
# ==============================

# global state for mouse callback
clicked_points = []        # list of (x, y)
calibrated = False
persp_M = None             # perspective transform matrix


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

    # outer border
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 255, 0), 2)

    # vertical lines
    for i in range(1, 8):
        x = i * square_w
        cv2.line(img, (x, 0), (x, h), (0, 255, 0), 1)

    # horizontal lines
    for j in range(1, 8):
        y = j * square_h
        cv2.line(img, (0, y), (w, y), (0, 255, 0), 1)

    return img


def mouse_callback(event, x, y, flags, param):
    global clicked_points, calibrated, persp_M

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < 4:
            clicked_points.append((x, y))
            calibrated = False   # will recompute when we have 4
        # ignore extra clicks after 4 until reset


def main():
    global clicked_points, calibrated, persp_M

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    window_name = "Camera - Click 4 Board Corners"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("Instructions:")
    print(" - Put the board on the table, don’t move camera after that.")
    print(" - Click the 4 corners of the BOARD in the camera window.")
    print(" - Order doesn’t matter; we will sort them.")
    print(" - Press 'r' to reset points if you mess up.")
    print(" - Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        if FLIP_HORIZONTAL:
            frame = cv2.flip(frame, 1)

        display = frame.copy()

        # draw clicked points and lines
        for i, (px, py) in enumerate(clicked_points):
            cv2.circle(display, (px, py), 5, (0, 0, 255), -1)
            cv2.putText(display, str(i + 1), (px + 5, py - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        if len(clicked_points) >= 2:
            cv2.polylines(display, [np.array(clicked_points, dtype=np.int32)],
                          isClosed=False, color=(0, 255, 255), thickness=1)

        # once we have 4 points, compute perspective transform (once)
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
            print("Calibrated perspective transform.")

        warped_board = None
        if calibrated and persp_M is not None:
            warped_board = cv2.warpPerspective(frame, persp_M,
                                               (BOARD_SIZE_PX, BOARD_SIZE_PX))
            warped_board = draw_chess_grid_full(warped_board)
            cv2.imshow("Board Top-Down with Grid", warped_board)

        # show instructions overlay
        if len(clicked_points) < 4:
            text = "Click 4 board corners"
        else:
            text = "Press 'r' to recalibrate, 'q' to quit"

        cv2.putText(display, text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            clicked_points = []
            calibrated = False
            persp_M = None
            print("Points reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
