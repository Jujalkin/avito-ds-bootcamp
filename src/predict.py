import os
import pandas as pd
from src.search import ArticleSearcher
from src.config import TEST_FILE, OUTPUT_DIR, MODELS_DIR


def generate_answer(alpha=None, top_k=None, stopwords=None, use_cross_encoder=True):
    """Генерируем финальный файл"""

    if alpha is None or top_k is None or stopwords is None:

        try:
            with open(os.path.join(MODELS_DIR, 'best_params.txt'), 'r') as f:
                lines = f.readlines()
                params = {}
                for line in lines:
                    if '=' in line:
                        key, val = line.strip().split('=')
                        params[key] = val
                alpha = float(params.get('alpha', 0.5))
                top_k = int(params.get('top_k', 200))
                stopwords = params.get('stopwords', 'True') == 'True'
                print('Параметры успешно загружены!')

        except FileNotFoundError:
            alpha = 0.5
            top_k = 200
            stopwords = True
            print('best_params.txt не найден, используем значения по умолчанию')

    searcher = ArticleSearcher(alpha=alpha, top_k_cand=top_k, use_cross_encoder=use_cross_encoder, remove_stopwords=stopwords)
    test_df = pd.read_feather(TEST_FILE)

    answers = []
    print(f'Обработка {len(test_df)} запросов...')
    for idx, row in test_df.iterrows():
        if idx % 50 == 0:
            print(f'Обработано {idx} запросов')
        pred_ids = searcher.search(row['query_text'], top_n=10)
        answers.append(' '.join(map(str, pred_ids)))

    test_df['answer'] = answers
    out_path = os.path.join(OUTPUT_DIR, 'answer.csv')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    test_df[['query_id', 'answer']].to_csv(out_path, index=False)
    print(f'Финальный файл сохранён: {out_path}')


if __name__ == '__main__':
    generate_answer()