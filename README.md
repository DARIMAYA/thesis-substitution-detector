# Thesis Substitution Detector

NLP-проект по выявлению приёмов подмены тезиса и увода от темы в дискуссионных текстах.

## Структура репозитория
- `configs/` — параметры моделей и порогов.
- `data/` — исходные, обработанные и тестовые примеры пар (`sample` лежит в репозитории для быстрой проверки).
- `src/` — загрузка данных, извлечение признаков (`embeddings`, `ner_shift`), модели (`baseline`, `nli_classifier`, `llm_judge`) и общий пайплайн `pipeline.py`.
- `experiments/` — исследовательские ноутбуки и сравнение метрик моделей.
- `app/` — веб-интерфейс на Streamlit для демонстрации.

## Быстрый старт

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py
