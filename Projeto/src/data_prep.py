import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

def load_and_split_data(test_size=0.2, random_state=42):
    # Carrega arquivos
    df_fake = pd.read_csv("data/raw/fake_or_real_news.csv")
    df_real = pd.read_csv("data/raw/real_news.csv")

    # Remove nulos
    df_fake = df_fake.dropna(subset=['text', 'label'])
    df_real = df_real.dropna(subset=['text', 'label'])

    # Combina datasets
    df = pd.concat([df_fake, df_real], ignore_index=True)

    # Mapear labels para 0/1
    df['label'] = df['label'].map({'FAKE':0, 'REAL':1})

    # Features e target
    X = df['text']
    y = df['label']

    # Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer
