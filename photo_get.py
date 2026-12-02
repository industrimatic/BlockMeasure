import sys
from datetime import datetime

import cv2

PATH = "new_images"
RESOLUTION = (1920, 1080)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])

width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))

print(f"实际分辨率: {width} x {height}")
print(f"实际帧率: {fps}")
print(f"实际编码格式: {fourcc}")

if not cap.isOpened():
    print("无法打开摄像头")
    sys.exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("无法获取图像")
        break

    cv2.imshow("USB Camera", frame)

    key = cv2.waitKey(1)
    if key == ord("c"):
        now = datetime.now()
        file_name = (
            f"{now.year}-{now.month}-{now.day}-{now.hour}-{now.minute}-{now.second}.jpg"
        )
        cv2.imwrite(
            f"./{PATH}/{file_name}",
            frame,
        )
        print(f"[info] save as {file_name}")

    elif key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
