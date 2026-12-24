import cv2
import numpy as np

# Load image
IMAGE_PATH = r"C:\Users\Admin\Downloads\sample cat img.jpg"

img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found or unsupported.")
    exit()

img = img.astype(np.float64)

# Log Transform
img_log = np.log1p(img)

# FFT
F = np.fft.fftshift(np.fft.fft2(img_log))

rows, cols = img.shape

u, v = np.meshgrid(
    np.arange(cols) - cols//2,
    np.arange(rows) - rows//2
)

D = np.sqrt(u**2 + v**2)

gammaL = 0.4
gammaH = 2.2
c = 1
D0 = 30

H = (gammaH-gammaL)*(1-np.exp(-c*(D**2/D0**2))) + gammaL

G = H * F

img_filtered_log = np.real(
    np.fft.ifft2(
        np.fft.ifftshift(G)
    )
)

img_filtered = np.expm1(img_filtered_log)

img_filtered = cv2.normalize(
    img_filtered,
    None,
    0,
    255,
    cv2.NORM_MINMAX
)

img_filtered = np.uint8(img_filtered)

cv2.imwrite("Q3_original.jpg", img.astype(np.uint8))
cv2.imwrite("Q3_homomorphic_filtered.jpg", img_filtered)

print("Done!")