# Previsão de Câncer de Mama com IA

## Equipe
- João Victor Ortelan — RA: 2225100959
Turma: X | Curso: Ciência da Computação | Noturno | Ano: 2025

## Problema
Prever se um paciente possui câncer de mama com base em exames clínicos. Importante para hospitais e clínicas que precisam de diagnósticos rápidos e precisos.

## Abordagem de IA
Classificação binária com Logistic Regression + StandardScaler. Métrica principal: Acurácia/F1.

## Dados
Dataset público do sklearn (`load_breast_cancer`). Colunas: 30 atributos clínicos, target: maligno/benigno.

## Como reproduzir
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.main
