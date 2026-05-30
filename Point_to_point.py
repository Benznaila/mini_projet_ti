import numpy as np
import Morphologie


def to_gray(image):
    if len(image.shape) == 2:
        return image
    
    b = image[:, :, 0].astype(np.float64)
    g = image[:, :, 1].astype(np.float64)
    r = image[:, :, 2].astype(np.float64)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return gray.astype(np.uint8)


def negative(image):
    return (255 - image).astype(np.uint8)


def brightness(image, beta=40):
    if len(image.shape) == 2:
        image = np.stack((image,) * 3, axis=-1)
    return np.clip(image.astype(np.int32) + beta, 0, 255).astype(np.uint8)


def contrast(image, alpha=1.3):
    if len(image.shape) == 2:
        image = np.stack((image,) * 3, axis=-1)
    return np.clip(alpha * image.astype(np.float64), 0, 255).astype(np.uint8)


def histogram(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)
    return np.bincount(image.flatten(), minlength=256).astype(np.float64) #ex: nbr hist[0]=10


def equalize_histogram(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    hist = np.bincount(image.flatten(), minlength=256)
    cdf = hist.cumsum() #cumulative distribution function
    #cfd[3]=hist[0]+hist[1]+hist[2]+hist[3]

    cdf_min = cdf[cdf > 0][0]
    size = image.size

   
    lut = np.clip(
        ((cdf - cdf_min) / (size - cdf_min) * 255), #normalisation apres etale sur tt l'echel
        0, 255
    ).astype(np.uint8)

    return lut[image]


def otsu(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)

    hist = np.bincount(image.flatten(), minlength=256).astype(np.float64)
    total = image.size
    sum_total = np.sum(hist * np.arange(256))# la moyenne globale des intensites

    sumB = 0.0 #sommme fond
    wB = 0.0 #poid fond
    best_t = 0 #meilleur seuil
    best_var = 0.0 #meilleur seperation

    for t in range(256):
        wB += hist[t]
        wF = total - wB #poid objet
        if wB == 0 or wF == 0:
            continue
        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF
        var = wB * wF * (mB - mF) ** 2 #plus diff meilleur seuil
        if var > best_var:
            best_var = var
            best_t = t

    
    return np.where(image > best_t, 255, 0).astype(np.uint8)


def skeleton(image):
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)
    return Morphologie.zhang_suen_thinning(image)
