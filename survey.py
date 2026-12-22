# survey.py — подсчёт ответов опроса из Google Форм
# В Google Формах: Ответы → «Скачать ответы (.csv)», файл назвать survey.csv
# Запуск: python survey.py  → выбрать номер вопроса → проценты + диаграмма

import csv
import matplotlib.pyplot as plt

with open("survey.csv", encoding="utf-8") as f:
    rows = list(csv.reader(f))

questions = rows[0]          # первая строка — тексты вопросов
answers = rows[1:]           # остальные строки — ответы людей
print(f"Всего ответов: {len(answers)}")
if len(answers) < 30:
    print("Внимание: для высокого балла нужно не меньше 30 ответов.")

# первый столбец — «Отметка времени», его не показываем
for i in range(1, len(questions)):
    print(f"  {i} — {questions[i]}")

while True:
    text = input("Номер вопроса: ").strip()
    if text.isdigit() and 1 <= int(text) < len(questions):
        q = int(text)
        break
    print("  Нет такого номера.")

counts = {}
for row in answers:
    answer = row[q].strip()
    if answer == "":
        continue                       # человек пропустил вопрос
    if answer in counts:
        counts[answer] += 1
    else:
        counts[answer] = 1

total = sum(counts.values())
for answer, n in sorted(counts.items(), key=lambda item: -item[1]):
    print(f"  {answer}: {n} ({n / total * 100:.0f}%)")

plt.barh(list(counts.keys()), list(counts.values()))
plt.title(questions[q])
plt.xlabel(f"Число ответов (всего {total})")
plt.tight_layout()
plt.savefig(f"survey_q{q}.png", dpi=150)
print(f"Диаграмма сохранена: survey_q{q}.png")
