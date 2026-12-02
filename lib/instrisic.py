import glob

import cv2
import numpy as np


def get_intrinsic(
    src_path: str = "new_images/",
    PATTERN_SIZE: tuple[int, int] = (11, 8),
    SQUARE_SIZE: float = 15.0,
    IMAGE_SIZE: tuple[int, int] = (1920, 1080),
):

    obj_points = []
    img_points = []

    objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
    objp[:, :2] = (
        np.mgrid[0 : PATTERN_SIZE[0], 0 : PATTERN_SIZE[1]].T.reshape(-1, 2)
        * SQUARE_SIZE
    )

    if src_path[-1] == "/":
        image_paths = glob.glob(f"{src_path}*.jpg")
    else:
        image_paths = glob.glob(f"{src_path}/*.jpg")

    for image_path in image_paths:
        img = cv2.imread(image_path)

        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(
                gray,
                PATTERN_SIZE,
                flags=(cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE),
            )
            if ret is False:
                print(f"[info] '{image_path}' is not a chessborad")

            else:
                criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001,
                )
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

                obj_points.append(objp.copy())
                img_points.append(corners)

    print(f"[info] detected images numbers = {len(obj_points)}")

    if len(obj_points) == 0:
        raise RuntimeError("[error] No valid calibration images")

    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, IMAGE_SIZE, None, None
    )

    return rms, K, D, rvecs, tvecs


if __name__ == "__main__":
    # rms, K, D, rvecs, tvecs = get_intrinsic(
    #     "instrisic_images/", (10, 7), 15.0, (640, 480)
    # )
    rms, K, D, rvecs, tvecs = get_intrinsic()
    print(rms)
    print("=======================")
    print(K)
    print("=======================")
    print(D)
