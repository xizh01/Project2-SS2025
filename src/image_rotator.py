import cv2

def rotateImage(image, angle):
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