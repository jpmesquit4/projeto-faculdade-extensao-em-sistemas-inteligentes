from src.load_data import load_and_split_data
from src.train_model import train_and_save
from src.evaluate import evaluate
import os

# Cria pasta do modelo
os.makedirs("model", exist_ok=True)

# 1. Carregar dados
X_train, X_test, y_train, y_test, vectorizer = load_and_split_data()

# 2. Treinar modelo
model = train_and_save(X_train, y_train)

# 3. Avaliar modelo
evaluate(model, X_test, y_test)
