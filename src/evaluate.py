import cv2
import time
import json
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
from typing import Any
from pathlib import Path
from cv2.typing import MatLike
from numpy.typing import NDArray
from collections.abc import Callable
from src.bboxes import prepare_bboxes
from src.img_slicing import ImageSlicer
from src.bboxes import overlap_pct, calc_eval_metrics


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


def save_results_as_json(model: str, measurement: str, results: dict):
    save_dict = result_dict()

    for measurement, res in results.items():
        for filename, obj in res.items():
            save_dict[measurement][filename] = obj.tolist() if isinstance(obj, np.ndarray) else obj

    with open(f"../../data/results/comparsion/{model}/{measurement}.json", "w") as fp:
        json.dump(save_dict, fp)


def load_results_from_json(model: str, measurement: str, load_as_numpy_arrays=False) -> dict[str, dict[str, Any]]:
    with open(f"../../data/results/comparsion/{model}/{measurement}.json") as json_file:
        results = json.loads(json_file.read())

        if load_as_numpy_arrays:
            for measurement, res in results.items():
                for filename, obj in res.items():
                    results[measurement][filename] = np.array(obj)

        return results


class ComparsionHelper:
    """Holding comparsion result dicts and functions to fill them"""

    model_name: str
    bbox_results: dict[str, dict[str, NDArray[np.int32]]]
    time_results: dict[str, dict[str, float]]
    eval_scores: dict[str, dict[str, NDArray]]

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.bbox_results = result_dict()
        self.time_results = result_dict()
        self.eval_scores = result_dict()

    def setPredictFn(self, predictFn: Callable[[MatLike, list[str]], NDArray[np.int32]]) -> None:
        """Sets the function that will used for predictions"""

        self.predict = predictFn

    def predict_all(self, measurement: str, imgs: dict[str, MatLike], prompts: list[str]) -> None:
        """Creates and saves predictions on given images and prompts"""

        for filename, img in tqdm(list(imgs.items())):
            bboxes, self.time_results[measurement][filename] = measure_time(self.predict, img, prompts)
            self.bbox_results[measurement][filename] = prepare_bboxes(bboxes, img.shape)

    def predict_sliced(self, img: MatLike, prompts: list[str]) -> NDArray:
        """Slices the given image and creates predictions for every slice"""

        bboxes = []
        slicer = ImageSlicer(img)
        for row_i, row in enumerate(slicer.slice().slices):
            for col_i, slice in enumerate(row):
                pred = self.predict(slice, prompts)
                bboxes += list(map(lambda bbox: slicer.scale_bbox_back(bbox, row_i, col_i), pred))
        return np.array(bboxes)

    def predict_all_sliced(self, measurement: str, imgs: dict[str, MatLike], prompts: list[str]) -> None:
        """Slices images and creates, saves predictions on given images and prompts"""

        for filename, img in tqdm(list(imgs.items())):
            bboxes, self.time_results[measurement][filename] = measure_time(self.predict_sliced, img, prompts)
            self.bbox_results[measurement][filename] = prepare_bboxes(bboxes, img.shape)

    def calc_eval_scores(self, images_raw: dict[str, MatLike], labels: dict) -> None:
        """Calculates IoU, precision, recall, f1 score and support for every image"""

        for measurement, res in self.bbox_results.items():
            for i, (filename, bboxes_pred) in enumerate(res.items()):
                img = images_raw[filename]
                name = Path(filename).stem
                bboxes_true = labels[name + ".json"]

                iou_score = overlap_pct(bboxes_true, bboxes_pred, img.shape[:2])
                precision, recall, f1_score, support = calc_eval_metrics(bboxes_true, bboxes_pred)

                self.eval_scores[measurement][filename] = np.array([iou_score, precision, recall, f1_score, support])

    def save_result_images(
        self, labels: dict[str, NDArray], images_raw: dict[str, MatLike], images_transformed: dict[str, MatLike]
    ) -> None:
        """Saves images overlayed with bounding box labels (green) and predictions (red) as png"""

        for measurement, res in self.bbox_results.items():
            folder_path = Path(f"../../data/results/comparsion/{self.model_name}/{measurement}")
            folder_path.mkdir(parents=True, exist_ok=True)

            for filename, bboxes_pred in res.items():
                name = Path(filename).stem
                img = images_transformed[filename] if "transf" in measurement else images_raw[filename]
                bboxes_true = labels[name + ".json"]
                file_path = (folder_path / f"{name}.png").absolute()
                img_with_bboxes = draw_bboxes_into_img(img, bboxes_pred, bboxes_true)
                img_with_bboxes = cv2.resize(img_with_bboxes, (img.shape[1] // 4, img.shape[0] // 4))
                if cv2.imwrite(str(file_path), cv2.cvtColor(img_with_bboxes, cv2.COLOR_RGB2BGR)) is False:
                    print("Can't write file: ", file_path)

    def plot_eval_scores(self) -> None:
        plot_eval_scores(self.eval_scores)

    # --------------------------
    # Saving and loading results
    # --------------------------

    def save_time_results(self) -> None:
        save_results_as_json(self.model_name, "time_results", self.time_results)

    def save_bbox_results(self) -> None:
        save_results_as_json(self.model_name, "bbox_results", self.bbox_results)

    def save_eval_scores(self) -> None:
        save_results_as_json(self.model_name, "eval_scores", self.eval_scores)

    def load_saved_results(self) -> None:
        self.bbox_results = load_results_from_json(self.model_name, "bbox_results", True)
        self.time_results = load_results_from_json(self.model_name, "time_results")
        self.eval_scores = load_results_from_json(self.model_name, "eval_scores", True)
