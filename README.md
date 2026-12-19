# Практическое задание по OpenCV — СПбГУ

Решение всех 25 пунктов из `задания по openCV.pdf`. Скрипт прогоняет
алгоритмы обработки изображений и складывает результаты в `output/`.

## Что внутри

| Путь | Что это |
|---|---|
| `solve.py` | основной скрипт: все 25 пунктов, результаты в `output/` |
| `OpenCV_практика.ipynb` | ноутбук с объяснениями и готовыми изображениями |
| `build_notebook.py` | генератор ноутбука из `solve.py` |
| `input/` | исходные изображения |
| `output/` | результаты по пунктам задания |
| `requirements.txt` | зависимости с зафиксированными версиями |
| `задания по openCV.pdf` | текст задания |

Использованы `cv2.imread`, `cvtColor`, `flip`, `getRotationMatrix2D`,
`warpAffine`, `convertScaleAbs`, `createCLAHE`, `LUT`, `equalizeHist`,
`threshold`, `findContours`, `drawContours`, `Sobel`, `GaussianBlur`, `dft`,
`erode`, `dilate`, `ORB_create`, `SIFT_create`.

## Исходные данные

- `input/source.png` — изображение со слайда 23 презентации к курсу
  (презентация в репозиторий не входит).
- `input/palette.png` — шаблон палитры для пункта 17 (строка 256 цветов).

## Требования

Python 3.10+ и пакеты из `requirements.txt`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`opencv-contrib-python` нужен из-за `cv2.SIFT_create`, `ipykernel` — для
запуска ноутбука.

## Как запустить

```bash
.venv/bin/python solve.py
```

Или открыть `OpenCV_практика.ipynb` и сделать **Run All** — изображения уже
встроены в ноутбук.

## Примечания

Результаты в `output/` именуются по номерам пунктов: `00_source.png`,
`01_orb.png`, `02_sift.png` и далее. Полный список — в конце `solve.py`.
