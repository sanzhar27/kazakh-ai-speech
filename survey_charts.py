# survey_charts.py — диаграммы опроса для документации и презентации
# Запуск: python survey_charts.py  (рядом survey.csv из Google Форм)
# Сохраняет survey_kz_ru.png, survey_tried.png, survey_action.png, survey_record.png

import csv
import matplotlib.pyplot as plt

with open("survey.csv", encoding="utf-8") as f:
    rows = list(csv.reader(f))
answers = rows[1:]
N = len(answers)
print("Ответов:", N)

# одинаковые подписи для казахского и русского (в форме «не понимает» записано по-разному)
SCALE = ["отлично, все понимает", "хорошо, но есть ошибки", "довольно много ошибок", "не понимает"]


def normalize(text):
    text = text.strip().lower()
    if text == "совсем не понимает":
        return "не понимает"
    return text


def count(column):
    """Считает, сколько раз встречается каждый ответ в столбце."""
    counts = {}
    for row in answers:
        a = normalize(row[column])
        if a:
            counts[a] = counts.get(a, 0) + 1
    return counts


def bar(column, title, filename, order=None):
    counts = count(column)
    labels = order if order else sorted(counts, key=lambda k: -counts[k])
    values = [counts.get(k, 0) for k in labels]
    plt.figure(figsize=(7, 3.2))
    plt.barh(labels[::-1], values[::-1], color="#0b6e4f")
    for i, v in enumerate(values[::-1]):
        plt.text(v + 0.1, i, f"{v} ({v / N * 100:.0f}%)", va="center")
    plt.title(title)
    plt.xlabel(f"Число ответов (всего {N})")
    plt.xlim(0, max(values) + 3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print("Сохранено:", filename, counts)


# 1) главная диаграмма: казахский против русского
kz = count(5)
ru = count(6)
y = list(range(len(SCALE)))
plt.figure(figsize=(8, 3.6))
plt.barh([i + 0.2 for i in y], [kz.get(s, 0) for s in SCALE], height=0.4, color="#d1495b", label="казахская речь")
plt.barh([i - 0.2 for i in y], [ru.get(s, 0) for s in SCALE], height=0.4, color="#2e6fd8", label="русская речь")
plt.yticks(y, SCALE)
plt.gca().invert_yaxis()
plt.xlabel(f"Число ответов (всего {N})")
plt.title("Насколько хорошо ИИ понимает вашу речь?")
plt.legend()
plt.tight_layout()
plt.savefig("survey_kz_ru.png", dpi=150)
plt.close()
print("Сохранено: survey_kz_ru.png", kz, ru)

# 2) остальные вопросы
bar(4, "Пробовали говорить с ИИ на казахском?", "survey_tried.png", ["да", "нет"])
bar(7, "Что вы делаете, если ИИ не понял речь?", "survey_action.png")
bar(8, "Записали бы 5 минут казахской речи для ИИ?", "survey_record.png", ["да", "может быть", "нет"])
