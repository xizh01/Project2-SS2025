import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from typing import Any
from cv2.typing import MatLike
from numpy.typing import NDArray
from collections.abc import Callable


def measure_time(func: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """Measures execution time and gives back function result and time delta"""

    start = time.time()
    result = func(*args, **kwargs)
    delta = time.time() - start

    return result, delta


def plot_mean_times(time_results: dict[str, dict[str, float]]) -> None:
    """Creates a bar plot of the mean execution time for every main dict entry"""
    means = {key: np.mean(list(value.values())) for key, value in time_results.items()}

    # Plot
    plt.bar(list(means.keys()), list(means.values()))
    plt.ylabel("Average execution time in s")
    plt.title("Execution time measurements")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def visualize_predictions(title: str, img: MatLike, bboxes_pred: NDArray[np.int32], bboxes_true: NDArray[np.int32]) -> Figure:
    """Shows the image with predicted bboxes in red and true bboxes in green"""

    img_with_boxes = np.asarray(img, copy=True)

    for x, y, x2, y2 in bboxes_pred:
        cv2.rectangle(img_with_boxes, (int(x), int(y)), (int(x2), int(y2)), (255, 0, 0), 8)

    for x, y, x2, y2 in bboxes_true:
        cv2.rectangle(img_with_boxes, (int(x), int(y)), (int(x2), int(y2)), (0, 255, 0), 4)

    plt.figure(figsize=(24, 12))
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(img_with_boxes, alpha=1)
    plt.show()

    return plt.gcf()
