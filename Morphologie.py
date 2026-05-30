import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter


def erosion(image, kernel=np.ones((3, 3))):
   
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)
    kh, kw = kernel.shape
    result = minimum_filter(image.astype(np.float64), size=(kh, kw))
    return result.astype(np.uint8)


def dilation(image, kernel=np.ones((3, 3))):
    
    if len(image.shape) == 3:
        image = np.mean(image, axis=2).astype(np.uint8)
    kh, kw = kernel.shape
    result = maximum_filter(image.astype(np.float64), size=(kh, kw))
    return result.astype(np.uint8)


def opening(image):
    return dilation(erosion(image))


def closing(image):
    return erosion(dilation(image))


def zhang_suen_thinning(image):
    
    img = (image > 127).astype(np.uint8)

    changing = True
    while changing:
        changing = False

        for step in [1, 2]:
            # Extraction vectorisée des 8 voisins (région intérieure)
            P1 = img[1:-1, 1:-1]
            P2 = img[0:-2, 1:-1]   # Nord
            P3 = img[0:-2, 2:]     # Nord-Est
            P4 = img[1:-1, 2:]     # Est
            P5 = img[2:,   2:]     # Sud-Est
            P6 = img[2:,   1:-1]   # Sud
            P7 = img[2:,   0:-2]   # Sud-Ouest
            P8 = img[1:-1, 0:-2]   # Ouest
            P9 = img[0:-2, 0:-2]   # Nord-Ouest

            # Condition B : nombre de voisins non-nuls
            C = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9

            # Condition A : nombre de transitions 0->1 dans la séquence
            seq = np.stack([P2, P3, P4, P5, P6, P7, P8, P9, P2], axis=0)
            transitions = np.sum((seq[:-1] == 0) & (seq[1:] == 1), axis=0)

            cond1 = (P1 == 1)
            cond2 = (C >= 2) & (C <= 6)
            cond3 = (transitions == 1)

            if step == 1:
                cond4 = (P2 * P4 * P6) == 0
                cond5 = (P4 * P6 * P8) == 0
            else:
                cond4 = (P2 * P4 * P8) == 0
                cond5 = (P2 * P6 * P8) == 0

            mask = cond1 & cond2 & cond3 & cond4 & cond5

            if mask.any():
                changing = True
                img[1:-1, 1:-1][mask] = 0

    return (img * 255).astype(np.uint8)