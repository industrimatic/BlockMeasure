import cv2
import numpy as np


def pixel_to_world(u, v, K, D, R, tvec, z=0.0):

    points = np.array([[[u, v]]], dtype=np.float64)
    normalized = cv2.undistortPoints(points, K, D)
    x, y = normalized[0, 0]

    dc = np.array([x, y, 1.0])
    Cw = -R.T @ tvec.reshape(3)
    dw = R.T @ dc

    Zc = (z - Cw[2]) / dw[2]

    Pw = Cw + Zc * dw

    return Pw


if __name__ == "__main__":

    RESOLUTION = (1920, 1080)

    def mouse_callback(event, u, v, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:
            Pw = pixel_to_world(u, v, K, D, R, tvec)

            print("Pixel:", u, v)
            print("World:", Pw)

    with np.load("./lib/camera_params.npz") as data:
        K = data["K"]
        D = data["D"]
        rvec = data["rvec"]
        tvec = data["tvec"]

    R, _ = cv2.Rodrigues(rvec)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])

    cv2.namedWindow("Measurement")
    cv2.setMouseCallback("Measurement", mouse_callback)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        cv2.drawFrameAxes(frame, K, D, rvec, tvec, 50.0, 2)

        cv2.imshow("Measurement", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
