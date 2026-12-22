# app.py — сайт «Планировщик сбора казахской речи для ИИ»
# Python-сервер считает всё (регрессия из regression.py), браузер только показывает.
# Запуск: python app.py  → сам откроется браузер с сайтом.

import json
import math
import os
import sys
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import regression

# чтобы русские буквы печатались на любом компьютере
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

WEB_DIR = os.path.join(regression.BASE_DIR, "web")
HAVE_HOURS = 12          # столько часов казахского было в обучении Whisper [Radford et al., 2023]

# Обучаем три модели один раз при запуске
MODELS = {}
for name in regression.MODELS:
    MODELS[name] = regression.train_model(name)


def get_number(query, name, min_value, max_value):
    """Достаёт число из запроса и проверяет его. При ошибке — ValueError с понятным текстом."""
    if name not in query:
        raise ValueError(f"Не указано поле «{name}»")
    text = query[name][0].replace(",", ".")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"«{text}» — это не число")
    if value < min_value or value > max_value:
        raise ValueError(f"Нужно число от {min_value} до {max_value}")
    return value


def get_model(query):
    name = query.get("model", ["small"])[0]
    if name not in MODELS:
        raise ValueError("Модель должна быть tiny, small или large")
    return MODELS[name]


def verdict(wer):
    """Переводит процент ошибок в понятные слова."""
    if wer >= 50:
        return "Пользоваться почти невозможно: ошибка в каждом втором слове"
    elif wer >= 20:
        return "Понять можно, но текст придётся сильно исправлять"
    else:
        return "Хорошее качество"


def api_info(query):
    m = get_model(query)
    return {"a": m["a"], "b": m["b"], "train": len(m["train"]), "test": len(m["test"]),
            "mae": regression.evaluate(m["a"], m["b"], m["test"]),
            "r2": regression.r_squared(m["a"], m["b"], m["points"])}


def api_predict(query):
    m = get_model(query)
    hours = get_number(query, "hours", 0.1, 1_000_000)
    wer = regression.predict_wer(m["a"], m["b"], hours)
    return {"wer": wer, "verdict": verdict(wer)}


def api_plan(query):
    """План сбора речи: цель → часы → сколько людей записать и сколько попросить."""
    m = get_model(query)
    target = get_number(query, "target", 1, 99)
    minutes = get_number(query, "minutes", 1, 120)
    share = get_number(query, "share", 1, 100)

    need = regression.hours_needed(m["a"], m["b"], target)
    extra = need - HAVE_HOURS
    if extra <= 0:
        return {"need": need, "extra": 0, "people": 0, "ask": 0,
                "text": "Для этой цели данных уже хватает: 12 часов достаточно."}

    people = math.ceil(extra * 60 / minutes)          # сколько человек должно записаться
    ask = math.ceil(people / (share / 100))          # скольких нужно попросить
    return {"need": need, "extra": extra, "people": people, "ask": ask,
            "now_wer": regression.predict_wer(m["a"], m["b"], HAVE_HOURS),
            "text": verdict(target)}


def api_languages(query):
    """Все языки: часы, реальная ошибка, прогноз и где язык использован."""
    m = get_model(query)
    train_names = [p[0] for p in m["train"]]
    test_names = [p[0] for p in m["test"]]
    result = []
    for row in m["rows"]:
        hours = float(row["hours"])
        wer_text = row["wer_" + m["model"]]
        if row["language"] in train_names:
            role = "обучение"
        elif row["language"] in test_names:
            role = "тест"
        else:
            role = "не взят (ошибка ≥ 100% или нет данных)"
        result.append({"language": row["language"], "hours": hours,
                       "wer": None if wer_text == "nan" else float(wer_text),
                       "pred": regression.predict_wer(m["a"], m["b"], hours),
                       "role": role})
    return result


ROUTES = {"/api/info": api_info, "/api/predict": api_predict,
          "/api/plan": api_plan, "/api/languages": api_languages}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ROUTES:
            try:
                data = ROUTES[url.path](parse_qs(url.query))
                self.send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                          "application/json; charset=utf-8")
            except ValueError as error:
                self.send(400, json.dumps({"error": str(error)}, ensure_ascii=False).encode("utf-8"),
                          "application/json; charset=utf-8")
        elif url.path == "/":
            with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        else:
            self.send(404, "Нет такой страницы".encode("utf-8"), "text/plain; charset=utf-8")

    def log_message(self, *args):
        pass                      # не засоряем окно сообщениями о каждом запросе


def main():
    # ищем свободный порт: пробуем 8000, 8001, ... 8010
    for port in range(8000, 8011):
        try:
            server = HTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        print("Не нашёл свободный порт 8000–8010")
        return

    address = f"http://127.0.0.1:{port}/"
    print("Сайт работает:", address)
    print("Не закрывайте это окно, пока пользуетесь сайтом. Выход — Ctrl+C.")
    if "--no-browser" not in sys.argv:    # для проверки без открытия браузера
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Сайт остановлен.")


if __name__ == "__main__":
    main()
