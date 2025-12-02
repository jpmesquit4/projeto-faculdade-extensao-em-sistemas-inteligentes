from sklearn.linear_model import LogisticRegression
import joblib

def train_and_save(X_train, y_train, model_path="model/logistic_model.pkl"):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # Salva o modelo
    joblib.dump(model, model_path)
    print(f"Modelo salvo em {model_path}")
    return model
