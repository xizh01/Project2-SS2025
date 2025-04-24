import cv2
import os

from cv2.typing import MatLike


def is_image(filename: str) -> bool:
    return any(filename.endswith(suffix) for suffix in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff"])


# Returns dict with key: filename, value: image as cv2.MatLike
def load_images(folder: str = "../data/test_drawings") -> dict[str, MatLike]:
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


if __name__ == "__main__":
    load_images("data/test_drawings")
