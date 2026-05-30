import numpy as np

def convolution2D(image, kernel):
    
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.float64)
    else:
        image = image.astype(np.float64)

    h, w = image.shape
    kh, kw = kernel.shape

    pad_h = kh // 2
    pad_w = kw // 2

    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

    result = np.zeros((h, w), dtype=np.float64)

    for i in range(h):
        for j in range(w):
            region = padded_image[i:i+kh, j:j+kw]
            result[i, j] = np.sum(region * kernel)

    return result  


def mean_filter(image):
    kernel = np.ones((3, 3)) / 9
    result = convolution2D(image, kernel)
    return np.clip(result, 0, 255).astype(np.uint8)


def median_filter(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    h, w = image.shape
    result = np.zeros_like(image)

    padded = np.pad(image, 1)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+3, j:j+3]
            result[i, j] = np.median(region)

    return result.astype(np.uint8)


def gaussian_filter(image):
    kernel = np.array([[1, 2, 1],
                       [2, 4, 2],
                       [1, 2, 1]]) / 16.0
    result = convolution2D(image, kernel)
    return np.clip(result, 0, 255).astype(np.uint8)


def sobel(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    gx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    gy = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float64)

    sx = convolution2D(image, gx)
    sy = convolution2D(image, gy)
    magnitude = np.sqrt(sx**2 + sy**2)

    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max() * 255
    return magnitude.astype(np.uint8)


def prewitt(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    gx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float64)
    gy = np.array([[-1, -1, -1],
                   [ 0,  0,  0],
                   [ 1,  1,  1]], dtype=np.float64)

    sx = convolution2D(image, gx)
    sy = convolution2D(image, gy)
    magnitude = np.sqrt(sx**2 + sy**2)

    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max() * 255
    return magnitude.astype(np.uint8)


def laplacian(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    kernel = np.array([[0,  1, 0],
                       [1, -4, 1],
                       [0,  1, 0]], dtype=np.float64)

    result = convolution2D(image, kernel)

    result = np.abs(result)
    if result.max() > 0:
        result = result / result.max() * 255
    return result.astype(np.uint8)


def unsharp_masking(image, alpha=1.5):
    
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    img_f = image.astype(np.float64)
    blurred_f = gaussian_filter(image).astype(np.float64)
    mask = img_f - blurred_f
    result = img_f + alpha * mask
    return np.clip(result, 0, 255).astype(np.uint8)
    """image originale = structure + détails
       image floue = structure seulement
       différence = détails"""