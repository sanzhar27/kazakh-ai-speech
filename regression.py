# regression.py — данные и модель (линейная регрессия по логарифмам)
# Идея: lg(ошибка) = a + b * lg(часы). На обычной шкале это кривая,
# а в логарифмах — прямая линия, и её можно найти линейной регрессией.

import csv
import math
import os
import sys

# папка, где лежит data.csv: рядом с программой (или внутри .exe)
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data.csv")

MODELS = ["tiny", "small", "large"]   # размеры Whisper, которые есть в data.csv
MAX_WER = 100                          # ошибка >= 100% значит «модель не работает», такие языки не берём


def load_data(path=DATA_PATH):
    """Читает таблицу: язык, часы аудио, ошибка (WER, %) для трёх моделей."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def prepare(rows, model):
    """Оставляет нужную модель и выбрасывает языки, где модель не работает."""
    points = []
    for row in rows:
        wer_text = row["wer_" + model]
        if wer_text == "nan":            # в статье нет числа для этого языка
            continue
        wer = float(wer_text)
        hours = float(row["hours"])
        if wer < MAX_WER and hours > 0:
            points.append((row["language"], hours, wer))
    return points


def split_train_test(points):
    """Каждый 5-й язык (по алфавиту) идёт в тест: 80% обучение / 20% тест."""
    points = sorted(points)
    train, test = [], []
    for i in range(len(points)):
        if i % 5 == 4:
            test.append(points[i])
        else:
            train.append(points[i])
    return train, test


def fit(train):
    """Метод наименьших квадратов: ищем a и b для lg(wer) = a + b * lg(hours)."""
    xs, ys = [], []
    for _, hours, wer in train:
        xs.append(math.log10(hours))
        ys.append(math.log10(wer))

    n = len(xs)
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n

    top, bottom = 0, 0
    for i in range(n):
        top += (xs[i] - x_mean) * (ys[i] - y_mean)
        bottom += (xs[i] - x_mean) ** 2

    b = top / bottom              # наклон: на сколько меняется lg(ошибки), если lg(часов) +1
    a = y_mean - b * x_mean       # сдвиг: линия проходит через «среднюю точку»
    return a, b


def predict_wer(a, b, hours):
    """Прогноз ошибки (%) по числу часов."""
    return 10 ** (a + b * math.log10(hours))


def hours_needed(a, b, target_wer):
    """Обратная задача: сколько часов нужно, чтобы ошибка стала target_wer %."""
    return 10 ** ((math.log10(target_wer) - a) / b)


def evaluate(a, b, test):
    """Средняя ошибка прогноза на тестовых языках (в пунктах WER)."""
    total = 0
    for _, hours, wer in test:
        total += abs(predict_wer(a, b, hours) - wer)
    return total / len(test)


def r_squared(a, b, points):
    """Насколько хорошо прямая объясняет точки в логарифмах (1 = идеально)."""
    ys = [math.log10(wer) for _, _, wer in points]
    y_mean = sum(ys) / len(ys)
    ss_res, ss_tot = 0, 0
    for (_, hours, wer), y in zip(points, ys):
        y_pred = a + b * math.log10(hours)
        ss_res += (y - y_pred) ** 2
        ss_tot += (y - y_mean) ** 2
    return 1 - ss_res / ss_tot


def train_model(model, path=DATA_PATH):
    """Всё вместе: данные → разделение → обучение. Возвращает словарь с результатами."""
    rows = load_data(path)
    points = prepare(rows, model)
    train, test = split_train_test(points)
    a, b = fit(train)
    return {"model": model, "a": a, "b": b, "points": points,
            "train": train, "test": test, "rows": rows}
