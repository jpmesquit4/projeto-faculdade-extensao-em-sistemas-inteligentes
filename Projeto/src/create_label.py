import pandas as pd

# Ler o CSV
df = pd.read_csv("data/raw/fake_or_real_news.csv")

# Criar a coluna 'label'
df['label'] = 'FAKE'  # ou 'REAL' se for notícias verdadeiras

# Salvar novamente apenas com text e label
df[['text','label']].to_csv("data/raw/fake_or_real_news.csv", index=False)

print("CSV atualizado com coluna 'label'!")
