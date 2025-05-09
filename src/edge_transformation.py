import cv2
import numpy as np
import matplotlib.pyplot as plt


def apply_transformation(image):
    kernel_horizontal = np.ones((1, 45))
    kernel_vertikal = np.ones((45, 1))

    im_convert = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    treshold, im_binary = cv2.threshold(im_convert, thresh=100, maxval=1, type=cv2.THRESH_BINARY)
    im_inverted = cv2.bitwise_not(im_binary)

    im_open_horizontal = cv2.morphologyEx(im_inverted, cv2.MORPH_OPEN, kernel_horizontal)
    im_diff_horizontal = im_inverted - im_open_horizontal
    im_open_vertikal = cv2.morphologyEx(im_diff_horizontal, cv2.MORPH_OPEN, kernel_vertikal)
    im_diff_vertikal = im_diff_horizontal - im_open_vertikal
    im_reinvert = cv2.bitwise_not(im_diff_vertikal)

    return im_reinvert


def plot_image(image, filename):
    plt.figure(figsize=(20, 50))
    plt.title(filename)
    plt.imshow(image, cmap='gray')  # Für Graustufenbilder
    plt.axis("off")
    plt.show()