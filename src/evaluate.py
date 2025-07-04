import cv2
import time
import textwrap
import numpy as np
import matplotlib.pyplot as plt

from typing import Any
from cv2.typing import MatLike
from numpy.typing import NDArray
from collections.abc import Callable

plt.style.use("ggplot")


def measure_time(func: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """Measures execution time and gives back function result and time delta"""

    start = time.time()
    result = func(*args, **kwargs)
    delta = time.time() - start

    return result, delta


def plot_mean_times(time_results: dict[str, dict[str, float]], name: str = "") -> None:
    """Creates a bar plot of the mean execution time for every main dict entry"""
    means = {key: np.mean(list(value.values())) for key, value in time_results.items()}

    # Plot
    plt.bar(list(means.keys()), list(means.values()))
    plt.ylabel("Average execution time in s")
    plt.title(f"Execution time measurements ({name})")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_model_scores(model_results: dict[str, NDArray], best_measurements: dict[str, str]) -> None:
    """Creates a sorted bar plot of the f1 scores"""

    model_names, scores = zip(*sorted(model_results.items(), key=lambda kv: kv[1][3]))
    model_names = list(map(lambda name: f"{name}\n {best_measurements[name]}", model_names))
    f1_scores = list(map(lambda r: r[3], scores))

    # Plot
    plt.bar(model_names, f1_scores)
    plt.ylabel("f1 score")
    plt.title("Models F1 scores")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def calc_mean_scores(eval_scores: dict[str, dict[str, NDArray]]) -> dict[str, NDArray]:
    """Creates numpy array with mean - iou_score, precision, recall, f1_score, support"""
    mean_scores: dict[str, NDArray] = {}
    for measurement, scores in eval_scores.items():
        mean_scores[measurement] = np.array(list(scores.values())).mean(axis=0)
    return mean_scores


def plot_mean_eval_scores(eval_scores: dict[str, dict[str, NDArray]], name: str = "") -> None:
    """Creates a grouped bar plot of the mean scores for every main dict entry"""
    mean_scores: dict[str, NDArray] = calc_mean_scores(eval_scores)

    values = list(mean_scores.values())
    num_groups = len(values)
    num_bars = len(values[0])
    x = np.arange(num_groups)
    bar_width = 0.15

    score_keys = ["iou_score", "precision", "recall", "f1_score"]  # "support"
    for i in range(len(score_keys)):
        plt.bar(x + i * bar_width, [val[i] for val in values], bar_width, label=score_keys[i])

    plt.ylim(0, 1)
    plt.xlabel("Measurement")
    plt.ylabel("Score")
    plt.title(f"Model scores ({name})", c="black")
    plt.xticks(x + bar_width * (num_bars - 1) / 2, list(mean_scores.keys()), rotation=45, ha="right")
    legend = plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    for text in legend.get_texts():
        text.set_color("black")

    plt.tight_layout()
    plt.show()


def plot_eval_scores_per_img(eval_scores: dict[str, dict[str, NDArray]], name: str = "") -> None:
    """Creates grouped bar plot for every single dict entry"""

    bar_width = 0.15
    first_entry = list(eval_scores.values())[0]
    score_keys = ["iou_score", "precision", "recall", "f1_score"]
    fig, axs = plt.subplots(len(eval_scores), len(first_entry), figsize=(len(eval_scores) * 4, 16))

    for x, scores in enumerate(eval_scores.values()):
        for y, filescores in enumerate(scores.values()):
            axs[x, y].set_xticks([])
            axs[x, y].set_yticks(np.arange(0, 1, 0.2) if y == 0 else [])
            for i, score in enumerate(filescores[:-1]):
                axs[x, y].bar(x + i * bar_width, score, bar_width, label=score_keys[i])
                axs[x, y].set_ylim(0, 1)

    ## Column descriptions
    for x, measurement in enumerate(list(eval_scores.keys())):
        axs[x, 0].set_ylabel(measurement)

    ## Row descriptions
    for y, filename in enumerate(list(first_entry.keys())):
        wrapped_label = "\n".join(textwrap.wrap("".join(filename.split(".")[:-1]), width=10))
        axs[0, y].set_title(wrapped_label, fontsize=8, rotation=90, c="black")

    plt.suptitle(f"Single image performance ({name})", c="black")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()


def plot_images_eval_scores(eval_scores: dict[str, dict[str, NDArray]], name: str = "") -> None:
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

    plt.ylim(0, 1)
    plt.xlabel("Measurement")
    plt.ylabel("Score")
    plt.title(f"Model scores ({name})", c="black")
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
