import cv2
import numpy as np

import instrisic

IMAGE_FILE = ""
RESOLUTION = (1920, 1080)
PATTERN_SIZE = (11, 8)
SQUARE_SIZE = 15.0  # mm

_, K, D, _, _ = instrisic.get_intrinsic()

objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
objp[:, :2] = (
    np.mgrid[0 : PATTERN_SIZE[0], 0 : PATTERN_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE
)
objp[:, 2] = -3.3

if IMAGE_FILE == "":
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
    ret, frame = cap.read()
    img = frame.copy()
    cap.release()

else:
    img = cv2.imread(IMAGE_FILE)

if img is None:
    raise RuntimeError("Image Load Failed")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

ret, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE)

if not ret:
    raise RuntimeError("Chessboard not detected")

criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
success, rvec, tvec = cv2.solvePnP(objp, corners, K, D)

if not success:
    raise RuntimeError("PnP failed")

R, _ = cv2.Rodrigues(rvec)

np.savez("./lib/camera_params.npz", K=K, D=D, rvec=rvec, tvec=tvec)

if __name__ == "__main__":

    print("Rotation matrix:")
    print(R)

    print("Translation vector:")
    print(tvec)

    cv2.drawFrameAxes(img, K, D, rvec, tvec, 45.0)

    while cv2.waitKey(1) != ord("q"):
        cv2.imshow("Desk coordinate system", img)

    cv2.destroyAllWindows()
