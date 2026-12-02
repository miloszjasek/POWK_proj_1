import numpy as np
import matplotlib.pyplot as plt

GRAYSCALE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
TOP_COLOR_VALUE = 255

SOBEL_HORIZONTAL = np.array([[-1, 0, 1],
                             [-2, 0, 2],
                             [-1, 0, 1]])

SOBEL_VERTICAL = np.array([[-1, -2, -1],
                           [ 0,  0,  0],
                           [ 1,  2,  1]])


def transform_image_to_array(image_path):
    image_array = plt.imread(image_path)

    if image_array.ndim == 3 and image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]

    if image_array.dtype != np.uint8:
        image_array = (image_array * TOP_COLOR_VALUE).round().astype(np.uint8)

    return image_array

def grayscale_array(array):
    return np.dot(array, GRAYSCALE_WEIGHTS).astype(np.uint8)

def threshold_array(gray, threshold):
    return np.where(gray >= threshold, TOP_COLOR_VALUE, 0).astype(np.uint8)

def get_otsu_threshold(gray):
    best_threshold = 0
    best_score = -1.0
    histogram = np.bincount(gray.ravel(), minlength=TOP_COLOR_VALUE + 1)
    prob = histogram / histogram.sum()
    levels = np.arange(TOP_COLOR_VALUE + 1)

    for threshold in levels:
        dark_weight = prob[:threshold].sum()
        bright_weight = prob[threshold:].sum()

        if dark_weight == 0 or bright_weight == 0:
            continue

        dark_mean = (levels[:threshold] * prob[:threshold]).sum() / dark_weight
        bright_mean = (levels[threshold:] * prob[threshold:]).sum() / bright_weight

        score = dark_weight * bright_weight * (dark_mean - bright_mean) ** 2

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, histogram

def add_gaussian_noise(image, sigma=20, mean=0):
    noise = np.random.normal(mean, sigma, image.shape)
    noisy = image.astype(float) + noise
    return np.clip(noisy, 0, TOP_COLOR_VALUE).astype(np.uint8)

def add_salt_and_pepper_noise(image, amount=0.05):
    noisy = image.copy()
    height, width = image.shape[:2]

    random_values = np.random.rand(height, width)
    noisy[random_values < amount / 2] = 0           
    noisy[random_values > 1 - amount / 2] = TOP_COLOR_VALUE
    return noisy

def add_poisson_noise(image, peak=30):
    expected_photons = image.astype(float) / TOP_COLOR_VALUE * peak
    photons = np.random.poisson(expected_photons)
    noisy = photons / peak * TOP_COLOR_VALUE
    return np.clip(noisy, 0, TOP_COLOR_VALUE).astype(np.uint8)

def convolve2d(image, kernel):
    kernel_h, kernel_w = kernel.shape
    pad_h, pad_w = kernel_h // 2, kernel_w // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    height, width = image.shape

    result = np.zeros((height, width), dtype=float)
    for i in range(kernel_h):
        for j in range(kernel_w):
            result += kernel[i, j] * padded[i:i + height, j:j + width]
    return result

def sobel(gray):
    gray = gray.astype(float)
    gradient_x = convolve2d(gray, SOBEL_HORIZONTAL)   # zmiana w poziomie
    gradient_y = convolve2d(gray, SOBEL_VERTICAL)     # zmiana w pionie
    strength = np.sqrt(gradient_x ** 2 + gradient_y ** 2)
    return strength, gradient_x, gradient_y

def thin_edges(strength, angle):
    height, width = strength.shape
    result = np.zeros((height, width))

    for y in range(1, height - 1):          # brzegi pomijamy, nie mają pełnych sąsiadów
        for x in range(1, width - 1):
            a = angle[y, x]

            if a < 22.5 or a >= 157.5:      # kierunek poziomy
                neighbor_1 = strength[y, x - 1]
                neighbor_2 = strength[y, x + 1]
            elif a < 67.5:                  # przekątna
                neighbor_1 = strength[y - 1, x - 1]
                neighbor_2 = strength[y + 1, x + 1]
            elif a < 112.5:                 # kierunek pionowy
                neighbor_1 = strength[y - 1, x]
                neighbor_2 = strength[y + 1, x]
            else:                           # druga przekątna
                neighbor_1 = strength[y - 1, x + 1]
                neighbor_2 = strength[y + 1, x - 1]

            if strength[y, x] >= neighbor_1 and strength[y, x] >= neighbor_2:
                result[y, x] = strength[y, x]

    return result

def hysteresis(strong, weak):
    height, width = strong.shape
    edges = strong.copy()
    to_visit = list(zip(*np.nonzero(strong)))

    while to_visit:
        y, x = to_visit.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and weak[ny, nx] and not edges[ny, nx]:
                    edges[ny, nx] = True
                    to_visit.append((ny, nx))

    return edges

def canny(gray, low_ratio=0.1, high_ratio=0.2, sigma=1.4):
    blurred = convolve2d(gray.astype(float), gaussian_kernel(5, sigma))   # krok 1

    strength, gradient_x, gradient_y = sobel(blurred)                     # krok 2
    angle = np.degrees(np.arctan2(gradient_y, gradient_x)) % 180

    thin = thin_edges(strength, angle)                                    # krok 3

    high = high_ratio * thin.max()                                        # krok 4
    low = low_ratio * thin.max()
    strong = thin >= high
    weak = (thin >= low) & ~strong

    edges = hysteresis(strong, weak)                                      # krok 5
    return (edges * TOP_COLOR_VALUE).astype(np.uint8)

def mean_filter(image, size=3):
    kernel = np.ones((size, size)) / (size * size)   # same jedynki, suma wag = 1
    result = convolve2d(image.astype(float), kernel)
    return np.clip(result, 0, TOP_COLOR_VALUE).astype(np.uint8)

def gaussian_kernel(size, sigma):
    axis = np.arange(size) - size // 2
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()

def gaussian_filter(image, size=5, sigma=1.0):
    kernel = gaussian_kernel(size, sigma)
    result = convolve2d(image.astype(float), kernel)
    return np.clip(result, 0, TOP_COLOR_VALUE).astype(np.uint8)

def median_filter(image, size=3):
    pad = size // 2
    padded = np.pad(image, pad, mode="edge")
    height, width = image.shape

    shifted_copies = []
    for i in range(size):
        for j in range(size):
            shifted_copies.append(padded[i:i + height, j:j + width])

    stacked = np.stack(shifted_copies)        # kształt (size*size, h, w)
    return np.median(stacked, axis=0).astype(np.uint8)

def mse(original, processed):
    difference = original.astype(float) - processed.astype(float)
    return np.mean(difference ** 2)

def psnr(original, processed):
    error = mse(original, processed)
    if error == 0:
        return float("inf")          # obrazy identyczne, log z nieskończoności
    return 10 * np.log10(TOP_COLOR_VALUE ** 2 / error)

def main():
    image_path = "images/cat.png"  # Replace with your image path
    image_array = transform_image_to_array(image_path)
    
    grayscale_image = grayscale_array(image_array)
    
    plt.imshow(grayscale_image, cmap="gray")
    plt.axis('off')
    plt.show()

    thresholded_image = threshold_array(grayscale_image, 128)
    plt.imshow(thresholded_image, cmap="gray")
    plt.axis('off')
    plt.show()

    threshold, _ = get_otsu_threshold(grayscale_image)
    thresholded_image = threshold_array(grayscale_image, threshold)
    plt.imshow(thresholded_image, cmap="gray")
    plt.axis('off')
    plt.show()
    
if __name__ == "__main__":
    main()
