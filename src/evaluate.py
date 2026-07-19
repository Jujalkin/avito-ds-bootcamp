import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.search import ArticleSearcher
from src.metrics import mean_avg_precision_at_k
from src.config import CALIBRATION_FILE, MODELS_DIR, ARTICLES_FILE, ALPHA_VALUES, TOP_K_VALUES, USE_STOPWORDS
from sentence_transformers import CrossEncoder
from src.config import CROSS_ENCODER_MODEL


def optimize_params(test_size=0.2, random_state=42):
    """
    Разделяем данные на train и val, подбираем alpha и стоп-слова на train (без кросс-энкодера),
    затем на val перебираем top_k с кросс-энкодером, используя кэшированные гибридные скоры
    """
    df = pd.read_feather(CALIBRATION_FILE)
    train_df, val_df = train_test_split(df, test_size=test_size, random_state=random_state)
    print(f'Train: {len(train_df)}, Val: {len(val_df)}')

    train_queries = train_df['query_text'].tolist()
    train_truths = [set(map(int, row['ground_truth'].split())) for _, row in train_df.iterrows()]

    # Подбираем alpha и использование/не использование стоп-слов на train (без кросс-энкодера)
    best_alpha = 0.5
    best_stopwords = True
    best_train_map = 0.0

    print('\nПодбираем alpha и использование/не использование стоп-слов на train (без кросс-энкодера) ')
    for sw in USE_STOPWORDS:
        for alpha in ALPHA_VALUES:
            print(f'\nПробуем: alpha={alpha:.2f}, stopwords={sw} ...')
            searcher = ArticleSearcher(alpha=alpha, top_k_cand=200, use_cross_encoder=False, remove_stopwords=sw)
            preds = [searcher.search(q, top_n=10) for q in train_queries]
            map_score = mean_avg_precision_at_k(preds, train_truths, k=10)
            print(f'MAP@10 = {map_score:.4f}')
            if map_score > best_train_map:
                best_train_map = map_score
                best_alpha = alpha
                best_stopwords = sw

    print(f'\nЛучшие параметры на train: alpha={best_alpha:.2f}, stopwords={best_stopwords}, MAP={best_train_map:.4f}')

    # Перебираем top_k на валидации с кэшированием гибридных скоров
    val_queries = val_df['query_text'].tolist()
    val_truths = [set(map(int, row['ground_truth'].split())) for _, row in val_df.iterrows()]

    total_articles = len(pd.read_feather(ARTICLES_FILE))
    searcher_base = ArticleSearcher(alpha=best_alpha, top_k_cand=total_articles,
                                    use_cross_encoder=False, remove_stopwords=best_stopwords)

    print('\nВычисляем гибридные скоры для валидации')
    hybrid_scores_list = []
    for idx, query in enumerate(val_queries):
        scores = searcher_base.get_hybrid_scores(query)
        hybrid_scores_list.append(scores)
    print('Гибридные скоры вычислены!')

    top_k_list = list(TOP_K_VALUES)
    if total_articles not in top_k_list:
        top_k_list.append(total_articles)
    top_k_list = sorted(top_k_list)

    print('\nПеребираем top_k на валидации (с кросс-энкодером)')
    best_top_k = 200
    best_val_map = 0.0
    top_k_results = {}

    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

    for top_k in top_k_list:
        print(f'Пробуем: top_k={top_k} ...')
        preds = []
        for query, hybrid_scores in zip(val_queries, hybrid_scores_list):
            top_indices = np.argsort(hybrid_scores)[-top_k:][::-1]
            candidate_ids = [searcher_base.article_ids[i] for i in top_indices]
            texts = [searcher_base.id_to_text.get(aid, '') for aid in candidate_ids]
            pairs = [[query, text] for text in texts if text]
            if pairs:
                scores = cross_encoder.predict(pairs, batch_size=32)
                sorted_indices = np.argsort(scores)[::-1]
                reranked = [candidate_ids[i] for i in sorted_indices if i < len(candidate_ids)]
                preds.append(reranked[:10])
            else:
                preds.append(candidate_ids[:10])
        map_score = mean_avg_precision_at_k(preds, val_truths, k=10)
        print(f'MAP@10 = {map_score:.4f}')
        top_k_results[top_k] = map_score
        if map_score > best_val_map:
            best_val_map = map_score
            best_top_k = top_k

    print(f'\nЛучший top_k на валидации: {best_top_k} (MAP={best_val_map:.4f})')

    # Сохраняем лучшие результаты
    with open(os.path.join(MODELS_DIR, 'best_params.txt'), 'w') as f:
        f.write(f'alpha={best_alpha}\n')
        f.write(f'top_k={best_top_k}\n')
        f.write(f'stopwords={best_stopwords}\n')
        f.write(f'train_map={best_train_map:.6f}\n')
        f.write(f'val_map={best_val_map:.6f}\n')
        for k, v in top_k_results.items():
            f.write(f'topk_{k}={v:.6f}\n')

    print('\nПараметры сохранены в best_params.txt!')
    return best_alpha, best_top_k, best_stopwords


if __name__ == '__main__':
    optimize_params()