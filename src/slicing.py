import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from cv2.typing import MatLike
from numpy.typing import NDArray
# from image_loader import load_images


type SlicesOfImage = list[list[MatLike]]


class ImageSlicer:
    """Class for slicing image and holding scale information"""

    img: MatLike
    __slice_px: float
    scale: float
    slices: SlicesOfImage

    def __init__(self, img: MatLike) -> None:
        self.img = img

    def slice(self, slice_px: int = 224, max_slices_per_side: int = 6) -> "ImageSlicer":
        """Slices the image and stores slices as property self.slices"""

        self.__slice_px = slice_px
        self.scale = self.__calc_scale(max_slices_per_side * slice_px)
        resized_img = self.__resized_img()
        height, width, _depth = resized_img.shape
        row_count, col_count = height // slice_px, width // slice_px

        def px_slice(i):
            return slice(slice_px * i, slice_px * (i + 1))

        self.slices = [[resized_img[px_slice(row_i), px_slice(col_i)] for col_i in range(col_count)] for row_i in range(row_count)]
        return self

    def save(self, outputFolder: str, filename: str) -> None:
        """Creates subdirectory inside output folder and saves slices as png images inside the new sub folder"""

        folder_path = Path(outputFolder) / Path(filename).stem
        folder_path.mkdir(parents=True, exist_ok=True)

        for row_i, row in enumerate(self.slices):
            for col_i, img_slice in enumerate(row):
                image_path = folder_path / f"{row_i}_{col_i}.png"
                cv2.imwrite(str(image_path), img_slice)

    def scale_bbox_back(self, bbox: NDArray[np.int32], row_i: int, col_i: int) -> NDArray[np.int32]:
        """Scales given slice bbox back to original image size"""

        x1, y1 = bbox[0] + col_i * self.__slice_px, bbox[1] + row_i * self.__slice_px
        x2, y2 = bbox[2] + col_i * self.__slice_px, bbox[3] + row_i * self.__slice_px

        return (np.array([x1, y1, x2, y2]) / self.scale).astype(np.int32)

    def __calc_scale(self, max_size: int) -> float:
        """Calculates scale used for image resizing and reverse"""

        height, width, _depth = self.img.shape
        return min(max_size / width, max_size / height)

    def __resized_img(self) -> MatLike:
        """Resizes image with calculated scale"""

        height, width, _depth = self.img.shape
        return cv2.resize(self.img, (int(width * self.scale), int(height * self.scale)))


def img_to_grid(img: MatLike, row: int, col: int) -> tuple[list[NDArray], int, int]:
    ww = [[i.min(), i.max()] for i in np.array_split(range(img.shape[0]), row)]
    hh = [[i.min(), i.max()] for i in np.array_split(range(img.shape[1]), col)]
    grid = [img[j:jj, i:ii] for j, jj in ww for i, ii in hh]
    return grid, len(ww), len(hh)


def plot_grid(grid: list[NDArray], row: int, col: int, h=50, w=50):
    fig, ax = plt.subplots(nrows=row, ncols=col)
    ax = np.array(ax).ravel()  # Macht aus ax IMMER eine flache Liste
    fig.set_figheight(h)
    fig.set_figwidth(w)
    for i in range(len(grid)):
        ax[i].imshow(grid[i], cmap="gray")  # Für Graustufenbilder
        ax[i].set_axis_off()
    plt.tight_layout()
    plt.show()


def slicing(all_images: dict[str, MatLike]) -> None:
    for filename, img in all_images.items():
        print(f"Durchlauf für Image: {filename}")
        height, width, depth = img.shape
        size_rows = int(height / 224)
        size_cols = int(width / 224)
        size = 4  # Anzahl Elemente
        rows = np.random.randint(size_rows, size_rows + 20, size)
        cols = np.random.randint(size_cols, size_cols + 20, size)
        for row in rows:
            for col in cols:
                print(f"Anzahl Rows: {row}, Anzahl Cols: {col}")
                grid, r, c = img_to_grid(img, row, col)
                plot_grid(grid, r, c)


# Save slices as image files in slices folder
# if __name__ == "__main__":
#    for filename, img in load_images("./data/test_drawings").items():
#        ImageSlicer(img).slice().save("./data/slices/raw/", filename)
