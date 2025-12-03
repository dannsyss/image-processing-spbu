"""Практическое задание по OpenCV: 25 преобразований изображения.

Исходное изображение взято из OpenCV.pptx (слайд 23).
Запуск:  .venv/bin/python solve.py
Результаты сохраняются в папку output/.
"""

from pathlib import Path

import cv2
import numpy as np

IN = Path("input")
OUT = Path("output")
OUT.mkdir(exist_ok=True)

# --- Загрузка (шаблон слайда 4 презентации) ----------------------------------
img = cv2.imread(str(IN / "source.png"))
if img is None:
    raise FileNotFoundError("input/source.png не найдено")
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # слайд 17

cv2.imwrite(str(OUT / "00_source.png"), img)


def save(name: str, arr: np.ndarray) -> None:
    cv2.imwrite(str(OUT / name), arr)
    print(f"{name}: {arr.shape}")


def white_balance(src: np.ndarray, gains_bgr) -> np.ndarray:
    """Умножение каналов B,G,R. В OpenCV порядок каналов BGR."""
    out = src.astype(np.float32) * np.array(gains_bgr, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# --- 1. ORB-признаки ---------------------------------------------------------
orb = cv2.ORB_create()
keypoints_orb, _ = orb.detectAndCompute(gray, None)
orb_img = cv2.drawKeypoints(
    img,
    keypoints_orb,
    None,
    color=(0, 255, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
)
print("ORB точек:", len(keypoints_orb))
save("01_orb.png", orb_img)

# --- 2. SIFT-признаки --------------------------------------------------------
sift = cv2.SIFT_create()
keypoints_sift, _ = sift.detectAndCompute(gray, None)
sift_img = cv2.drawKeypoints(
    img,
    keypoints_sift,
    None,
    color=(0, 0, 255),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
)
print("SIFT точек:", len(keypoints_sift))
save("02_sift.png", sift_img)

# --- 3. Границы Кэнни (слайд 20) ---------------------------------------------
blur_canny = cv2.GaussianBlur(gray, (3, 3), 0)
edges = cv2.Canny(blur_canny, 100, 200)
save("03_canny.png", edges)

# --- 4. Оттенки серого -------------------------------------------------------
save("04_grayscale.png", gray)

# --- 5. HSV (слайд 17) -------------------------------------------------------
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
save("05_hsv.png", hsv)

# --- 6. Отражение по правой границе (слайд 18, flipCode=1) -------------------
flip_right = cv2.flip(img, 1)
save("06_flip_right.png", flip_right)

# --- 7. Отражение по нижней границе (слайд 18, flipCode=0) -------------------
flip_bottom = cv2.flip(img, 0)
save("07_flip_bottom.png", flip_bottom)

# --- 8. Поворот на 45 градусов (слайд 21) ------------------------------------
center = (w // 2, h // 2)
M45 = cv2.getRotationMatrix2D(center, 45, 1.0)
rot45 = cv2.warpAffine(img, M45, (w, h))
save("08_rotate45.png", rot45)

# --- 9. Поворот на 30 градусов вокруг заданной точки -------------------------
point = (int(w * 0.3), int(h * 0.3))  # "заданная точка"
M30 = cv2.getRotationMatrix2D(point, 30, 1.0)
rot30 = cv2.warpAffine(img, M30, (w, h))
save("09_rotate30_point.png", rot30)

# --- 10. Сдвиг на 10 пикселей вправо -----------------------------------------
Mshift = np.float32([[1, 0, 10], [0, 1, 0]])
shifted = cv2.warpAffine(img, Mshift, (w, h))
save("10_shift_right10.png", shifted)

# --- 11. Яркость -------------------------------------------------------------
brighter = cv2.convertScaleAbs(img, alpha=1.0, beta=40)
save("11_brightness.png", brighter)

# --- 12. Контраст: CLAHE из презентации, слайды 53–55 ------------------------
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l_ch, a_ch, b_ch = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
l_clahe = clahe.apply(l_ch)
contrast = cv2.cvtColor(cv2.merge((l_clahe, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
save("12_contrast.png", contrast)

# --- 13. Гамма-преобразование ------------------------------------------------
gamma = 0.5
gamma_lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
gamma_img = cv2.LUT(img, gamma_lut)
save("13_gamma.png", gamma_img)

# --- 14. Гистограмная эквалайзация -------------------------------------------
equalized = cv2.equalizeHist(gray)
save("14_equalize.png", equalized)

# --- 15. Тёплый баланс белого ------------------------------------------------
# BGR: синий чуть уменьшаем, красный увеличиваем
warm = white_balance(img, (0.9, 1.0, 1.15))
save("15_warm.png", warm)

# --- 16. Холодный баланс белого ----------------------------------------------
cool = white_balance(img, (1.15, 1.0, 0.9))
save("16_cool.png", cool)

# --- 17. Цветовая палитра по заданному шаблону -------------------------------
# В качестве шаблона используется небольшой файл input/palette.png (256x1):
t = np.linspace(0, 1, 256)
palette = np.zeros((1, 256, 3), dtype=np.uint8)
palette[0, :, 0] = ((1 - t) * 200 + t * 30).astype(np.uint8)  # B
palette[0, :, 1] = ((1 - t) * 80 + t * 120).astype(np.uint8)  # G
palette[0, :, 2] = ((1 - t) * 30 + t * 220).astype(np.uint8)  # R
cv2.imwrite(str(IN / "palette.png"), palette)

palette_img = cv2.applyColorMap(gray, palette.reshape(256, 1, 3))
save("17_palette.png", palette_img)

# --- 18. Бинаризация (слайд 22) ----------------------------------------------
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
save("18_binary.png", binary)

# --- 19. Контуры на бинаризованном изображении (слайд 46) --------------------
contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contour_img = np.zeros_like(img)
cv2.drawContours(contour_img, contours, -1, (255, 255, 255), 1)
print("контуров (бинарное):", len(contours))
save("19_contours_binary.png", contour_img)

# --- 20. Контуры после Собеля (слайды 43–45) ---------------------------------
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
gradient = cv2.magnitude(sobel_x, sobel_y)
gradient8 = cv2.convertScaleAbs(gradient)
_, edge_binary = cv2.threshold(gradient8, 50, 255, cv2.THRESH_BINARY)
edge_contours, _ = cv2.findContours(edge_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
edge_contour_img = np.zeros_like(img)
cv2.drawContours(edge_contour_img, edge_contours, -1, (0, 255, 0), 1)
print("контуров (Собель):", len(edge_contours))
save("20_contours_sobel.png", edge_contour_img)

# --- 21. Размытие (слайды 19, 27) --------------------------------------------
blurred = cv2.GaussianBlur(img, (7, 7), 0)
save("21_blur.png", blurred)

# --- 22 и 23. Фильтрация Фурье -----------------------------------------------
dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)
crow, ccol = h // 2, w // 2

# маска «медленных» частот: квадрат в центре
mask_low = np.zeros((h, w, 2), dtype=np.uint8)
mask_low[crow - 30: crow + 30, ccol - 30: ccol + 30] = 1
mask_high = np.ones_like(mask_low) - mask_low


def fourier_back(mask: np.ndarray) -> np.ndarray:
    shifted = np.fft.ifftshift(dft_shift * mask)
    inverse = cv2.idft(shifted)
    magnitude = cv2.magnitude(inverse[:, :, 0], inverse[:, :, 1])
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# 22. только быстрые частоты (контуры, резкие переходы)
high_freq = fourier_back(mask_high)
save("22_fourier_high.png", high_freq)

# 23. только медленные частоты (фон, общее освещение)
low_freq = fourier_back(mask_low)
save("23_fourier_low.png", low_freq)

# --- 24. Эрозия --------------------------------------------------------------
kernel = np.ones((3, 3), dtype=np.uint8)
erosion = cv2.erode(binary, kernel, iterations=1)
save("24_erosion.png", erosion)

# --- 25 (последний пункт списка). Диляция ------------------------------------
dilation = cv2.dilate(binary, kernel, iterations=1)
save("25_dilation.png", dilation)

print("\nГотово. Файлы созданы в", OUT.resolve())
