# graph.py — рисует точки языков и линию регрессии, казахский и русский выделены
# Запуск: python graph.py  → сохраняет graph_tiny.png, graph_small.png, graph_large.png

import matplotlib.pyplot as plt
import regression

for model in regression.MODELS:
    m = regression.train_model(model)

    for lang, hours, wer in m["points"]:
        if lang == "Kazakh":
            plt.scatter(hours, wer, color="red", s=80, zorder=3)
            plt.annotate("казахский", (hours, wer), xytext=(6, 6), textcoords="offset points")
        elif lang == "Russian":
            plt.scatter(hours, wer, color="blue", s=80, zorder=3)
            plt.annotate("русский", (hours, wer), xytext=(6, 6), textcoords="offset points")
        else:
            plt.scatter(hours, wer, color="gray", s=20)

    # линия прогноза: считаем ошибку для часов от 0,1 до 30 000
    line_hours = []
    h = 0.1
    while h <= 30000:
        line_hours.append(h)
        h *= 1.2
    line_wer = [regression.predict_wer(m["a"], m["b"], h) for h in line_hours]
    plt.plot(line_hours, line_wer, color="black", label="прогноз (регрессия)")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Часы речи в обучении (логарифмическая шкала)")
    plt.ylabel("Ошибка WER, % (логарифмическая шкала)")
    plt.title(f"Whisper {model}: чем больше данных, тем меньше ошибка")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"graph_{model}.png", dpi=150)
    plt.close()
    print("Сохранено:", f"graph_{model}.png")
