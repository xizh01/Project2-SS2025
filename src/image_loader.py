import cv2
import os

from cv2.typing import MatLike


def is_image(filename: str) -> bool:
    return any(filename.endswith(suffix) for suffix in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff"])


def load_images(folder: str = "../data/test_drawings") -> list[MatLike]:
    paths = os.listdir(folder)
    imgs = [
        cv2.imread(os.path.join(folder, filename), cv2.IMREAD_GRAYSCALE) for filename in paths if is_image(filename)
    ]

    # Filter and print all unreadable images
    imgs_filtered = []
    for i in range(len(imgs)):
        print(f"Warning: Can not read file {paths[i]}") if imgs[i] is None else imgs_filtered.append(imgs[i])

    print(f"Loaded {len(imgs_filtered)} images.")

    # Return filtered list of cv2 images
    return [img for img in imgs if img is not None]


if __name__ == "__main__":
    print(len(load_images("data/test_drawings")))
