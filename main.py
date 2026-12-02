import cv2
import numpy as np

from lib.measure import pixel_to_world

RESOLUTION = (1920, 1080)

start_clip = 180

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

while True:
    ret, frame = cap.read()

    if ret == False:
        print("[error] cannot read the image")
        raise RuntimeError("[error] cannot read the image")

    show_image = frame.copy()

    cv2.drawFrameAxes(show_image, K, D, rvec, tvec, 45.0)

    detected_area = frame[start_clip:, :, :].copy()
    cv2.line(
        show_image, (0, start_clip), (RESOLUTION[0] - 1, start_clip), (0, 255, 255), 2
    )

    gray = cv2.cvtColor(detected_area, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)

        x, y, w, h = cv2.boundingRect(largest)
        y += start_clip

        u_center = x + w / 2
        v_center = y + h / 2
        cv2.rectangle(show_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(show_image, (int(u_center), int(v_center)), 5, (0, 0, 255), -1)

        center_world = pixel_to_world(u_center, v_center, K, D, R, tvec, -10.0)
        x, y, z = center_world
        cv2.putText(
            show_image,
            text=f"center: {x:.2f}, {y:.2f}, {z:.2f}",
            org=(10, 30),  # 文字左下角坐标 (x, y)
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # 字体
            fontScale=1.0,  # 字体大小
            color=(255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,  # 抗锯齿，让文字更平滑
        )

        points_world = np.array([[x, y, 0.0], [x, y, -20.0]], dtype=np.float64)
        points_image, _ = cv2.projectPoints(points_world, rvec, tvec, K, D)

        bottom_center_image = points_image[0, 0]
        top_center_image = points_image[1, 0]

        cv2.circle(
            show_image,
            (int(bottom_center_image[0]), int(bottom_center_image[1])),
            5,
            (255, 0, 0),
            -1,
        )
        cv2.circle(
            show_image,
            (int(top_center_image[0]), int(top_center_image[1])),
            5,
            (0, 255, 0),
            -1,
        )

    cv2.imshow("mask", mask)
    cv2.imshow("camera", show_image)

    key = cv2.waitKey(1)
    if key == ord("q"):
        print("[info] Key Interrupt")
        break

cap.release()
cv2.destroyAllWindows()
