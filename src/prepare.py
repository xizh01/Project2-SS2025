import cv2
import numpy as np

from cv2.typing import MatLike


def prepare_image_for_model(img_arr: MatLike) -> MatLike:
    height = img_arr.shape[0]
    width = img_arr.shape[1]

    kernel_size = int(width / height * 3)  # Defining Kernel Size in relation to height and width
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size < 3:
        kernel_size = 3

    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    inverted_img = cv2.bitwise_not(img_arr)
    dilated_img = cv2.dilate(inverted_img, kernel, iterations=1)  # Making Measurements and Lines Thicker
    invert_dilated_img = cv2.bitwise_not(dilated_img)

    new_width = 352 * 4  # Width would be 1408...
    ratio = new_width / width  # We need this ratio to keep the proportional height and width relationship of the image
    new_height = int(height * ratio)  # To define our new height, we just have to multiply our current height with the calculated ratio
    new_dimensions = (new_width, new_height)
    resized = cv2.resize(invert_dilated_img, new_dimensions, interpolation=cv2.INTER_AREA)

    return resized
