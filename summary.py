import pandas as pd
import train_production as tp   # импорт не должен запускать обучение

df = pd.read_csv("dataset/QualiData_2026.csv")
# подставьте реальные имена из train_production.py
model = tp.build_nn(df)        # проверьте сигнатуру функции
model.summary()