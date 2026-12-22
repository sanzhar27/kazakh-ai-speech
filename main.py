# main.py — программа с меню: прогноз ошибки распознавания речи Whisper
# Запуск: python main.py  (рядом должны лежать regression.py и data.csv)

import sys
import regression

# чтобы русские буквы печатались на любом компьютере
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

MODEL_NAMES = {"tiny": "Whisper tiny (39M)",
               "small": "Whisper small (244M)",
               "large": "Whisper large-v2 (1,55B)"}


def read_number(prompt, min_value, max_value):
    """Спрашивает число, пока пользователь не введёт правильное."""
    while True:
        text = input(prompt).strip().replace(",", ".")
        try:
            value = float(text)
        except ValueError:
            print("  Это не число. Попробуйте ещё раз.")
            continue
        if value < min_value or value > max_value:
            print(f"  Нужно число от {min_value} до {max_value}.")
        else:
            return value


def choose_model():
    """Выбор размера модели: tiny, small или large-v2."""
    print("\nКакую модель Whisper взять?")
    print("  1 — tiny (самая маленькая)")
    print("  2 — small (средняя)")
    print("  3 — large-v2 (самая большая)")
    while True:
        choice = input("Ваш выбор: ").strip()
        if choice == "1":
            return "tiny"
        elif choice == "2":
            return "small"
        elif choice == "3":
            return "large"
        else:
            print("  Введите 1, 2 или 3.")


def show_formula(m):
    print(f"\nМодель: {MODEL_NAMES[m['model']]}")
    print(f"Формула: ошибка = 10^({m['a']:.3f} {m['b']:+.3f} · lg(часы))")
    print(f"Обучение: {len(m['train'])} языков, тест: {len(m['test'])} языков")


def predict_by_hours(m):
    hours = read_number("Сколько часов речи на языке? ", 0.1, 1_000_000)
    wer = regression.predict_wer(m["a"], m["b"], hours)
    print(f"  Прогноз ошибки: {wer:.1f}%")
    if wer >= 50:
        print("  Пользоваться почти невозможно: ошибается в каждом втором слове.")
    elif wer >= 20:
        print("  Понять можно, но текст придётся сильно исправлять.")
    else:
        print("  Хорошее качество.")


def hours_for_target(m):
    target = read_number("Какую ошибку хотим получить (в %)? ", 1, 99)
    hours = regression.hours_needed(m["a"], m["b"], target)
    print(f"  Нужно примерно {hours:,.0f} ч речи.".replace(",", " "))
    print("  Казахского в обучении Whisper было 12 ч, русского 9 761 ч.")


def check_language(m):
    """Сравнить реальную ошибку языка с прогнозом линии."""
    name = input("Язык по-английски (например, Kazakh): ").strip().capitalize()
    for row in m["rows"]:
        if row["language"] == name:
            hours = float(row["hours"])
            wer_text = row["wer_" + m["model"]]
            pred = regression.predict_wer(m["a"], m["b"], hours)
            print(f"  {name}: {hours:g} ч речи в обучении, прогноз ошибки {pred:.1f}%")
            if wer_text == "nan":
                print("  Реальной ошибки для этой модели в статье нет.")
                return
            wer = float(wer_text)
            print(f"  Реальная ошибка: {wer}%")
            if wer >= regression.MAX_WER:
                print("  Ошибка >= 100%: модель на этом языке не работает, в обучение его не брали.")
            elif wer > pred:
                print("  Язык хуже, чем ожидается по количеству данных.")
            else:
                print("  Язык не хуже, чем ожидается по количеству данных.")
            return
    print("  Такого языка нет в данных. Список языков — пункт 6 меню.")


def list_languages(m):
    """Показать все языки: часы и реальную ошибку выбранной модели."""
    print(f"\n{'Язык':<16}{'Часы':>9}{'Ошибка':>9}")
    for row in sorted(m["rows"], key=lambda r: -float(r["hours"])):
        print(f"{row['language']:<16}{float(row['hours']):>9g}{row['wer_' + m['model']]:>8}%")


def test_report(m):
    """Проверка на языках, которых модель не видела при обучении."""
    print(f"\n{'Язык':<12}{'Часы':>8}{'Реально':>10}{'Прогноз':>10}")
    for lang, hours, wer in m["test"]:
        pred = regression.predict_wer(m["a"], m["b"], hours)
        print(f"{lang:<12}{hours:>8g}{wer:>9.1f}%{pred:>9.1f}%")
    mae = regression.evaluate(m["a"], m["b"], m["test"])
    r2 = regression.r_squared(m["a"], m["b"], m["points"])
    print(f"Средняя ошибка прогноза: {mae:.1f} п.;  r² = {r2:.2f}")


def main():
    print("Сколько казахской речи нужно ИИ? Прогноз ошибки Whisper")
    m = regression.train_model(choose_model())
    show_formula(m)

    while True:
        print("\nМеню:")
        print("  1 — прогноз ошибки по числу часов")
        print("  2 — сколько часов нужно до нужной ошибки")
        print("  3 — сравнить язык с прогнозом")
        print("  4 — проверка на тестовых языках")
        print("  5 — сменить модель")
        print("  6 — список всех языков")
        print("  0 — выход")
        choice = input("Ваш выбор: ").strip()

        if choice == "1":
            predict_by_hours(m)
        elif choice == "2":
            hours_for_target(m)
        elif choice == "3":
            check_language(m)
        elif choice == "4":
            test_report(m)
        elif choice == "5":
            m = regression.train_model(choose_model())
            show_formula(m)
        elif choice == "6":
            list_languages(m)
        elif choice == "0":
            print("До свидания!")
            break
        else:
            print("  Нет такого пункта, введите число от 0 до 6.")


if __name__ == "__main__":
    main()
