"""Собирает OpenCV_практика.ipynb из solve.py."""

import re
from pathlib import Path

import nbformat as nbf

source = Path("solve.py").read_text(encoding="utf-8")
lines = source.splitlines()

marker = re.compile(r"^# --- (.+?)\s*-+\s*$")
first_idx = next(i for i, line in enumerate(lines) if marker.match(line))
header = "\n".join(lines[:first_idx]).strip("\n")

sections = []
name, buf = None, []
for line in lines[first_idx:]:
    m = marker.match(line)
    if m:
        if name is not None:
            sections.append((name, "\n".join(buf).strip("\n")))
        name, buf = m.group(1), []
    else:
        buf.append(line)
if name is not None:
    sections.append((name, "\n".join(buf).strip("\n")))

# sections[0] — загрузка изображения, остальное — задания
setup_code = header + "\n\n" + sections[0][1] + """

import matplotlib.pyplot as plt


def show(title, arr):
    plt.figure(figsize=(7, 5))
    if arr.ndim == 2:
        plt.imshow(arr, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()


show("Исходное изображение", cv2.imread(str(OUT / "00_source.png"), cv2.IMREAD_UNCHANGED))
"""

descriptions = [
    "1. Найти все ORB features точки на изображении",
    "2. Найти все SIFT features точки на изображении",
    "3. Найти canny edges на изображении",
    "4. Перевести изображение в grayscale",
    "5. Перевести изображение в HSV",
    "6. Отразить изображение по правой границе",
    "7. Отразить изображение по нижней границе",
    "8. Повернуть изображение на 45 градусов",
    "9. Повернуть изображение на 30 градусов вокруг заданной точки",
    "10. Сместить изображение на 10 пикселей вправо",
    "11. Изменить яркость изображения",
    "12. Изменить контраст изображения (CLAHE, как в презентации)",
    "13. Сделать гамма-преобразование",
    "14. Сделать гистограмную эквайлизацию",
    "15. Изменить баланс белого, сделать более «тёплую» картинку",
    "16. Изменить баланс белого, сделать более «холодную» картинку",
    "17. Изменить цветовую палитру по заданному шаблону",
    "18. Сделать бинаризацию изображения",
    "19. Найти контуры на бинаризированном изображении",
    "20. Найти контуры, применив фильтр Собеля",
    "21. Сделать размытие изображения",
    "22 и 23. Фильтрация Фурье: оставить только быстрые частоты, затем только медленные",
    "24. Применить операцию эрозии к изображению",
    "25. Применить операцию диляции к изображению",
]

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

nb.cells.append(
    nbf.v4.new_markdown_cell(
        "# Практическое задание по OpenCV\n"
        "\n"
        "Все преобразования сделаны по шаблонам из `OpenCV.pptx`. "
        "Исходное изображение взято со слайда 23 презентации.\n"
        "\n"
        "Результаты каждого пункта сохраняются в папку `output/` и выводятся ниже."
    )
)
nb.cells.append(nbf.v4.new_code_cell(setup_code))

for title, (_, code) in zip(descriptions, sections[1:]):
    saved = re.findall(r'save\(\s*"([^"]+)"', code)
    show_lines = "\n".join(
        f'show("{f}", cv2.imread(str(OUT / "{f}"), cv2.IMREAD_UNCHANGED))'
        for f in saved
    )
    nb.cells.append(nbf.v4.new_markdown_cell("### " + title))
    nb.cells.append(nbf.v4.new_code_cell(code + "\n\n" + show_lines))

nb.cells.append(
    nbf.v4.new_markdown_cell(
        "**Примечания.**\n"
        "- У поворота и сдвига размер холста остаётся исходным,"
        " поэтому углы могут обрезаться — как в примере из презентации.\n"
        "- Для «палитры по шаблону» используется файл "
        "`input/palette.png` (строка из 256 цветов)."
        "- Для SIFT нужен пакет `opencv-contrib-python`."
    )
)

out = Path("OpenCV_практика.ipynb")
nbf.write(nb, out)
print("Создан", out, "ячеек:", len(nb.cells))
