import cv2
from pathlib import Path
import numpy as np

image_path = Path("data") / "raw" / "2.jpeg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Could not read: {image_path}")


def resize_image(img, max_length=1000):
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_length:
        return img, 1.0

    scale = max_length / longest
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray,(5,5), 0)
    return gray


def find_board_quad(edge_image): ## Find the largest quadrilateral from all the detected edges 
    contours, _ = cv2.findContours(edge_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ## Sort contours by area 
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for i ,cnt in enumerate(contours[:5]):
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, closed=True)
        print(f"#{i}: area={cv2.contourArea(cnt):.0f}, vertices={len(approx)}")
        if len(approx) == 4:
            return approx

    return None



def order_corners(detected_quad):  ## take detected corners from find_board_quad and reorder them
    corners = np.array(detected_quad, dtype=np.float32)
    corners_array = np.reshape(corners, (4,2))
    # print(corners_array)

    reordered_corners = np.zeros((4,2), dtype=np.float32)
    s = corners_array.sum(axis=1)
    # print(s)
    diff = np.diff(corners_array, axis=1)
    # print(diff)

    top_left_id =  np.argmin(s)
    top_right_id = np.argmin(diff)
    bottom_right_id = np.argmax(s)
    bottom_left_id = np.argmax(diff)

    reordered_corners[0] = corners_array[top_left_id]
    reordered_corners[1] = corners_array[top_right_id]
    reordered_corners[2] = corners_array[bottom_right_id]
    reordered_corners[3] = corners_array[bottom_left_id]

    if len({top_left_id, top_right_id, bottom_right_id, bottom_left_id}) != 4:
        raise ValueError("Could not uniquely order board corners")
    # print(reordered_corners)
    return reordered_corners

def warp_board(img, src_corners, size=800):
    dst = np.array([(0,0), (size - 1, 0), (size -1 , size - 1), (0, size - 1)], dtype=np.float32)    ##square of given size
    H = cv2.getPerspectiveTransform(src_corners, dst)
    warped = cv2.warpPerspective(img, H, (size,size))
    # print(dst)
    return warped, H


def draw_grid(warped, size=800):
    vis = warped.copy()
    for i in range(1, 8):
        pos = i * size // 8
        cv2.line(vis, (0, pos), (size, pos), (0, 0, 255), 3)
        cv2.line(vis, (pos, 0), (pos, size), (0, 0, 255), 3)
    return vis

resized, _ = resize_image(image)
processed_image = preprocess_image(resized)

vis = resized.copy()

detected_edges = cv2.Canny(processed_image, 50, 150, L2gradient=False)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
closed_edges = cv2.morphologyEx(detected_edges, cv2.MORPH_CLOSE, kernel)

detected_quad = find_board_quad(closed_edges)
if detected_quad is not None:
    cv2.drawContours(resized, [detected_quad], -1, (0,255,0), 3)
    cv2.imshow("Biggest quadrilateral", resized)
    cv2.waitKey(0)

    reordered_corners = order_corners(detected_quad)
    warped, H = warp_board(resized, reordered_corners, size=800)
    cv2.imwrite("data/outputs/warped_debug.jpg", warped)
    cv2.imshow("warped image", warped)
    cv2.waitKey(0)

    ### Crop borders manually 
    margin = 45
    margin_top = 45
    margin_bottom = 50
    h,w = warped.shape[:2]
    cropped_img = warped.copy()
    cropped_img = cropped_img[margin_top : h - margin_bottom, margin: w - margin]
    cropped_img = cv2.resize(cropped_img, (800,800))

    gridlines = draw_grid(cropped_img)
    cv2.imwrite("data/outputs/gridlines.jpg", gridlines)
    cv2.imshow("grid lines", gridlines)
    cv2.waitKey(0)    
