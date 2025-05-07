import numpy as np
import matplotlib.pyplot as plt

def img_to_grid(img, row, col):
    ww = [[i.min(), i.max()] for i in np.array_split(range(img.shape[0]), row)]
    hh = [[i.min(), i.max()] for i in np.array_split(range(img.shape[1]), col)]
    grid = [img[j:jj, i:ii] for j, jj in ww for i, ii in hh]
    return grid, len(ww), len(hh)


def plot_grid(grid, row, col, h=50, w=50):
    fig, ax = plt.subplots(nrows=row, ncols=col)
    ax = np.array(ax).ravel()  # Macht aus ax IMMER eine flache Liste
    fig.set_figheight(h)
    fig.set_figwidth(w)
    for i in range(len(grid)):
        ax[i].imshow(grid[i], cmap='gray')  # Für Graustufenbilder
        ax[i].set_axis_off()
    plt.tight_layout()
    plt.show()


def slicing(all_images):
    for filename, img in all_images.items():
        print(f"Durchlauf für Image: {filename}")
        height, width, depth = img.shape
        size_rows = int(height/224)
        size_cols = int(width/224)
        size = 4 # Anzahl Elemente
        rows = np.random.randint(size_rows, size_rows+20, size)
        cols = np.random.randint(size_cols, size_cols+20, size)
        for row in rows:
            for col in cols:
                print(f"Anzahl Rows: {row}, Anzahl Cols: {col}")
                grid, r, c = img_to_grid(img, row, col)
                plot_grid(grid, r, c)