import os
from src.build_index import build_indexes
from src.evaluate import optimize_params
from src.predict import generate_answer
from src.config import MODELS_DIR


if __name__ == "__main__":

    for flag in [True, False]:
        if not os.path.exists(os.path.join(MODELS_DIR, f'bm25_index_stop_{flag}.pkl')):
            print(f"Построение индексов (stopwords={flag})")
            build_indexes(remove_stopwords=flag)
        else:
            print(f"Индексы для stopwords={flag} уже существуют!")

    if not os.path.exists(os.path.join(MODELS_DIR, 'best_params.txt')):
        print("Проводим оптимизацию параметров")
        optimize_params()
    else:
        print("best_params.txt уже существует, пропускаем")

    print("Генерируем answer.csv")
    generate_answer(use_cross_encoder=True)
    print("Ура, всё готово!!")