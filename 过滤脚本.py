import cv2
import numpy as np
import os
import pandas as pd


def calculate_sky_ratio(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([100, 43, 46])
    upper_blue = np.array([124, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    sky_pixels = cv2.countNonZero(mask)
    total_pixels = image.shape[0] * image.shape[1]
    return sky_pixels / total_pixels

def extract_building_crop(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    kernel = np.ones((15, 15), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    max_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour)

    crop_img = image[y:y + h, x:x + w]
    return crop_img

def batch_process(input_dir, output_dir, sky_threshold=0.4):
    os.makedirs(output_dir, exist_ok=True)
    log = []

    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(('.jpg', '.png')):
            continue
        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue

        sky_ratio = calculate_sky_ratio(img)
        if sky_ratio > sky_threshold:
            log.append([filename, '剔除', f'天空占比{sky_ratio:.2%}'])
            continue

        building_img = extract_building_crop(img)
        if building_img is None:
            log.append([filename, '剔除', '未检测到建筑轮廓'])
            continue

        resized = cv2.resize(building_img, (1024, 1024))
        cv2.imwrite(os.path.join(output_dir, filename), resized)
        log.append([filename, '成功', f'天空占比{sky_ratio:.2%}'])

    df = pd.DataFrame(log, columns=['文件名', '处理状态', '备注'])
    df.to_csv(os.path.join(output_dir, 'process_log.csv'), index=False)
    print(f'处理完成，有效图片：{len(df[df["处理状态"] == "成功"])}张')


if __name__ == '__main__':
    batch_process('./street_view_raw', './street_view_cleaned')