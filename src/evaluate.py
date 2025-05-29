import cv2
import time
import json
import numpy as np
import matplotlib.pyplot as plt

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


def plot_eval_scores(eval_scores: dict[str, dict[str, NDArray]]) -> None:
    """Creates a grouped bar plot of the mean scores for every main dict entry"""
    mean_scores: dict[str, NDArray] = {}
    for measurement, scores in eval_scores.items():
        mean_scores[measurement] = np.array(list(scores.values())).mean(axis=0)[:-1]

    values = list(mean_scores.values())
    num_groups = len(values)
    num_bars = len(values[0])
    x = np.arange(num_groups)
    bar_width = 0.15

    score_keys = ["iou_score", "precision", "recall", "f1_score", "support"]
    for i in range(num_bars):
        plt.bar(x + i * bar_width, [val[i] for val in values], bar_width, label=score_keys[i])

    plt.xlabel("Measurement")
    plt.ylabel("Score")
    plt.title("Model scores")
    plt.xticks(x + bar_width * (num_bars - 1) / 2, list(mean_scores.keys()), rotation=45, ha="right")
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))

    plt.tight_layout()
    plt.show()


def draw_bboxes_into_img(img: MatLike, bboxes_pred: NDArray[np.int32], bboxes_true: NDArray[np.int32]) -> MatLike:
    """Shows the image with predicted bboxes in red and true bboxes in green"""

    img_with_bboxes = np.asarray(img, copy=True)

    for x, y, x2, y2 in bboxes_pred:
        cv2.rectangle(img_with_bboxes, (int(x), int(y)), (int(x2), int(y2)), (255, 0, 0), 8)

    for x, y, x2, y2 in bboxes_true:
        cv2.rectangle(img_with_bboxes, (int(x), int(y)), (int(x2), int(y2)), (0, 255, 0), 4)

    return img_with_bboxes


def visu(title: str, img: MatLike) -> None:
    plt.figure(figsize=(24, 12))
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(img, alpha=1)
    plt.show()


def result_dict() -> dict[str, dict]:
    return {key: {} for key in ["raw", "transformed", "sliced", "transfAndSliced"]}


def save_results(name: str, results: dict):
    save_dict = result_dict()

    for measurement, res in results.items():
        for filename, obj in res.items():
            save_dict[measurement][filename] = obj.tolist() if isinstance(obj, np.ndarray) else obj

    with open(f"../../data/results/comparsion/owlv2/{name}.json", "w") as fp:
        json.dump(save_dict, fp)
