import os
import json
import numpy as np


class BoundingBoxPipeline:
    def __init__(self, bboxes: np.ndarray, img_shape: tuple[int, int]):
        self.bboxes = bboxes
        self.bbox_count = len(self.bboxes)
        self.img_shape = img_shape
        pass

    def remove_edge_bboxes(self, edge_pct: float) -> "BoundingBoxPipeline":
        """
        Remove bounding boxes that are located on the edges of the image.

        This function filters out bounding boxes that fall within a specified percentage
        of the image's edges. The percentage is defined by the `edge_pct` parameter,
        which determines how much of the image's width and height will be considered
        as the edge area. Bounding boxes that have any corner (top-left or bottom-right)
        within this edge area will be removed from the list of bounding boxes.

        Parameters:
        ----------
        edge_pct : float
            The percentage of the image's dimensions to consider as the edge area.
            For example, if edge_pct is set to 10, then the outer 10% of the image
            width and height will be excluded from the bounding box consideration.

        Returns:
        -------
        BoundingBoxPipeline
            The updated instance of the BoundingBoxPipeline with edge bounding boxes removed.
        """

        t_x_bottom, t_y_bottom = self.img_shape[1] / 100 * edge_pct, self.img_shape[0] / 100 * edge_pct
        t_x_upper, t_y_upper = self.img_shape[1] - t_x_bottom, self.img_shape[0] - t_y_bottom

        # fmt: off
        self.bboxes = self.bboxes[ 
            (self.bboxes[:, 0] > t_x_bottom) & (self.bboxes[:, 0] < t_x_upper)
            & (self.bboxes[:, 1] > t_y_bottom) & (self.bboxes[:, 1] < t_y_upper)
            & (self.bboxes[:, 2] > t_x_bottom) & (self.bboxes[:, 2] < t_x_upper)
            & (self.bboxes[:, 3] > t_y_bottom) & (self.bboxes[:, 3] < t_y_upper)
        ] 
        # fmt: on

        print(f"Removed {self.count_changes()} box on the edge.")
        return self

    def remove_too_big_bboxes(self, area_thresehold_pct: float) -> "BoundingBoxPipeline":
        """
        Remove bounding boxes that exceed a specified area threshold.

        This function filters out bounding boxes that have an area larger than a
        defined percentage of the total image area. The area threshold is calculated
        based on the `area_thresehold_pct` parameter, which represents the maximum
        allowable area as a percentage of the image's total area. Bounding boxes
        with an area greater than this threshold will be removed from the list.

        Parameters:
        ----------
        area_thresehold_pct : float
            The percentage of the total image area that defines the maximum allowable
            area for bounding boxes. For example, if area_thresehold_pct is set to 5,
            then bounding boxes with an area greater than 5% of the total image area
            will be removed.

        Returns:
        -------
        BoundingBoxPipeline
            The updated instance of the BoundingBoxPipeline with oversized bounding
            boxes removed.
        """

        t_a = self.img_shape[1] * self.img_shape[0] / 100 * area_thresehold_pct

        # bbox area: (xmax - xmin) * (ymax - ymin)
        self.bboxes = self.bboxes[bboxes_area(self.bboxes) < t_a]

        print(f"Removed {self.count_changes()} too big boxes.")
        return self

    def combine_intersecting_boxes(self) -> "BoundingBoxPipeline":
        """
        Combine intersecting bounding boxes into single boxes.

        This function iteratively checks for intersecting bounding boxes within the
        current list of bounding boxes. When two or more bounding boxes are found to
        intersect, they are combined into a single bounding box. The process continues
        until no more intersections are found, ensuring that all overlapping boxes are
        merged.

        Returns:
        -------
        BoundingBoxPipeline
            The updated instance of the BoundingBoxPipeline with intersecting bounding
            boxes combined into single boxes.
        """

        found_intersection = True
        while found_intersection:
            found_intersection = False
            new_bboxes = []
            idx_to_delete = np.zeros(self.bboxes.shape[0], dtype=bool)
            visited = set()
            for i, b1 in enumerate(self.bboxes):
                if i in visited:
                    continue
                visited.add(i)
                for j, b2 in enumerate(self.bboxes):
                    if j in visited:
                        continue
                    if is_intersecting(b1, b2):
                        visited.add(j)
                        idx_to_delete[i] = True
                        idx_to_delete[j] = True
                        new_bboxes.append(combine_boxes(b1, b2))
            self.bboxes = np.delete(self.bboxes, idx_to_delete, axis=0)
            found_intersection = len(new_bboxes) > 0
            if found_intersection:
                self.bboxes = np.concatenate((self.bboxes, new_bboxes))

        print(f"Combined {self.count_changes() * 2} boxes.")
        return self

    def count_changes(self) -> int:
        old_count = self.bbox_count
        self.bbox_count = len(self.bboxes)
        return old_count - self.bbox_count

    def output(self) -> np.ndarray:
        return self.bboxes


def is_intersecting_1D(min1: float, min2: float, max1: float, max2: float) -> bool:
    return max1 >= min2 and max2 >= min1


# (xmin, ymin, xmax, ymax)
def is_intersecting(b1: np.ndarray, b2: np.ndarray) -> bool:
    return is_intersecting_1D(b1[0], b2[0], b1[2], b2[2]) and is_intersecting_1D(b1[1], b2[1], b1[3], b2[3])


def combine_boxes(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    return np.array(
        [
            min(b1[0], b2[0]),  # xmin
            min(b1[1], b2[1]),  # ymin
            max(b1[2], b2[2]),  # xmax
            max(b1[3], b2[3]),  # ymax
        ]
    )


# Expected shape [[x,y], [x,y], ...]
def polygon_to_bbox(polygon: list[list[float, float]]) -> np.ndarray:
    min_x, max_x = np.inf, 0
    min_y, max_y = np.inf, 0

    for x, y in polygon:
        if x < min_x:
            min_x = x
        elif x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        elif y > max_y:
            max_y = y

    return np.array([min_x, min_y, max_x, max_y])


def bboxes_area(bboxes: np.ndarray) -> np.ndarray:
    return (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])


def bboxes_to_mask(bboxes: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(img_shape, dtype=bool)
    for x1, y1, x2, y2 in bboxes:
        mask[int(y1) : min(int(y2), img_shape[0]), int(x1) : min(int(x2), img_shape[0])] = True

    return mask


# Calculates overlap in percent
def overlap_pct(bboxes_true: np.ndarray, bboxes_pred: np.ndarray, img_shape: tuple[int, int]) -> float:
    mask_true = bboxes_to_mask(bboxes_true, img_shape)
    mask_pred = bboxes_to_mask(bboxes_pred, img_shape)

    mask_overlap = mask_pred & mask_true
    mask_union = mask_pred | mask_true

    # Formula: https://stackoverflow.com/questions/25349178/calculating-percentage-of-bounding-box-overlap-for-image-detector-evaluation
    return mask_overlap.sum() / mask_union.sum()


def labelme_json_to_bboxes(path: str) -> np.ndarray:
    bboxes = []
    with open(path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    for shape in labels["shapes"]:
        match shape["shape_type"]:
            case "rectangle":
                bboxes.append(np.array(shape["points"]).flatten())
            case "polygon":
                bboxes.append(polygon_to_bbox(shape["points"]))
                pass
            case shape:
                print(f"Unkown shape type: {shape}")

    return np.array(bboxes)


# Returns dict with key: filename, value: image as cv2.MatLike
def load_labels_as_bboxes(folder: str = "../data/labels") -> dict[str, np.ndarray]:
    filenames = os.listdir(folder)
    label_paths = [os.path.join(folder, filename) for filename in filenames if filename.endswith(".json")]

    # Filter and print all unreadable images
    labels_filtered = {}
    for i in range(len(label_paths)):
        try:
            labels_filtered[filenames[i]] = labelme_json_to_bboxes(label_paths[i])
        except Exception as ex:
            print(f"Warning: Can not read file {filenames[i]}: ", ex)

    print(f"Loaded {len(labels_filtered)} label files as bounding box lists.")

    return labels_filtered


if __name__ == "__main__":
    labels = load_labels_as_bboxes("./data/labels")
    print(
        overlap_pct(
            labels["_NX1926_Neue_Skizze_Befestigung_dwg_image0.json"],
            labels["_NX1926_Neue_Skizze_Dreistern_dwg_image0.json"],
            (4961, 3508),
        )
    )
