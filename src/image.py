import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from cv2.typing import MatLike
from numpy.typing import NDArray


def apply_edge_transformation(image: MatLike) -> MatLike:
    kernel_horizontal = np.ones((1, 45))
    kernel_vertikal = np.ones((45, 1))

    im_convert = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    treshold, im_binary = cv2.threshold(im_convert, thresh=100, maxval=1, type=cv2.THRESH_BINARY)
    im_inverted = cv2.bitwise_not(im_binary)

    im_open_horizontal = cv2.morphologyEx(im_inverted, cv2.MORPH_OPEN, kernel_horizontal)
    im_diff_horizontal: NDArray = im_inverted - im_open_horizontal
    im_open_vertikal = cv2.morphologyEx(im_diff_horizontal, cv2.MORPH_OPEN, kernel_vertikal)
    im_diff_vertikal = im_diff_horizontal - im_open_vertikal
    im_reinvert = cv2.bitwise_not(im_diff_vertikal)

    return im_reinvert


def apply_hough_transformation(image: MatLike) -> MatLike:

    im_cvt = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(im_cvt, (5, 5), 0)

    height, width = im_cvt.shape
    edges_lines = cv2.Canny(blurred, threshold1=100, threshold2=200)
    lines = cv2.HoughLinesP(edges_lines, 1, np.pi / 180, threshold=100, minLineLength=35, maxLineGap=15)
    img_with_lines = cv2.cvtColor(im_cvt.copy(), cv2.COLOR_GRAY2BGR)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(img_with_lines, (x1, y1), (x2, y2), (255, 255, 255), 5)

    converted = cv2.cvtColor(img_with_lines, cv2.COLOR_BGR2GRAY)

    circles = cv2.HoughCircles(converted, cv2.HOUGH_GRADIENT, dp=1, minDist=150,
                           param1=200, param2=100, minRadius=25, maxRadius=750)
    
    img_with_shapes = cv2.cvtColor(img_with_lines.copy(), cv2.COLOR_BGR2RGB)

    if circles is not None:
        circles = np.uint16(np.around(circles))
        print(f"Es wurden {len(circles[0])} Kreise erkannt.")
        for i in circles[0, :]:
            # Kreisumrandung zeichnen
            cv2.circle(img_with_shapes, (i[0], i[1]), i[2], (255, 255, 255), 5)

            # Kreismittelpunkt zeichnen
            cv2.circle(img_with_shapes, (i[0], i[1]), 2, (255, 255, 255), 3)

    return img_with_shapes


def rotate_image(image: MatLike, angle: float) -> MatLike:
    height, width = image.shape[:2]
    center = (width / 2, height / 2)

    # Rotationsmatrix holen
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1)

    # Berechne die neue Bounding Box
    abs_cos = abs(rotation_matrix[0, 0])
    abs_sin = abs(rotation_matrix[0, 1])
    new_width = int(height * abs_sin + width * abs_cos)
    new_height = int(height * abs_cos + width * abs_sin)

    # Matrix anpassen, um Bild in die Mitte zu verschieben
    rotation_matrix[0, 2] += new_width / 2 - center[0]
    rotation_matrix[1, 2] += new_height / 2 - center[1]

    # Bild rotieren mit neuer Größe
    rotated_image = cv2.warpAffine(image, rotation_matrix, (new_width, new_height))

    return rotated_image


def prepare_image_for_model(img_arr: MatLike) -> MatLike:
    """Make lines in image thicker for better model detection"""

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


def plot_image(image: MatLike, filename: str) -> None:
    plt.figure(figsize=(20, 50))
    plt.title(filename)
    plt.imshow(image, cmap="gray")  # Für Graustufenbilder
    plt.axis("off")
    plt.show()


def is_image(filename: str) -> bool:
    return any(filename.endswith(suffix) for suffix in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff"])


def load_images(folder: str = "../data/test_drawings") -> dict[str, MatLike]:
    """Loads images from files and returns dict with key: filename, value: image as cv2.MatLike"""

    filenames = os.listdir(folder)
    imgs = [cv2.imread(os.path.join(folder, filename)) for filename in filenames if is_image(filename)]

    # Filter and print all unreadable images
    imgs_filtered = {}
    for i in range(len(imgs)):
        if imgs[i] is None:
            print(f"Warning: Can not read file {filenames[i]}")
        else:
            imgs_filtered[filenames[i]] = imgs[i]

    print(f"Loaded {len(imgs_filtered)} images.")

    return imgs_filtered


def save_transformed_image(image: MatLike, filename: str) -> None:
    current_path = Path.cwd()
    target_dir = current_path.parent / "data" / "transformated_images"
    # Ordner erstellen, falls er nicht existiert
    target_dir.mkdir(parents=True, exist_ok=True)
    # Zielpfad
    image_path = target_dir / filename

    # Bild speichern
    cv2.imwrite(str(image_path), image)
    # print(f"Bild gespeichert unter: {image_path}")


def seg_to_binary_mask(seg_mask: NDArray, threshold: float) -> NDArray:
    """Convert segmentation to binary mask by threshold"""

    return seg_mask > threshold


def bin_img(img: MatLike) -> MatLike:
    """Convert image to bin image"""
    return cv2.threshold(img, 187, 255, cv2.THRESH_BINARY)[1]


def calc_scale(original_shape: tuple[int, int], target_shape: tuple[int, int]) -> tuple[float, float]:
    """Caclulates the scale between two sizes"""
    return (target_shape[0] / original_shape[0], target_shape[0] / original_shape[0])


if __name__ == "__main__":
    load_images("data/test_drawings")
