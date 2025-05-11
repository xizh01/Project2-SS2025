import os
import cv2
from pathlib import Path

def save_transformed_image(image, filename):

    current_path = Path.cwd()
    target_dir = current_path.parent / "data" / "transformated_images"
    # Ordner erstellen, falls er nicht existiert
    target_dir.mkdir(parents=True, exist_ok=True)
    # Zielpfad
    image_path = target_dir / filename

    # Bild speichern
    cv2.imwrite(str(image_path), image)
    # print(f"Bild gespeichert unter: {image_path}")