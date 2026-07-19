import os
import pickle
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
from src.config import ARTICLES_FILE, MODELS_DIR, EMBEDDING_MODEL
from src.preprocess import get_full_text, prepare_for_embedding, tokenize_for_bm25


def build_indexes(remove_stopwords=True):
    """
    Подготавливаем тексты статей и строим два типа индексов:
    - текстовый BM25 для поиска по ключевым словам
    - векторный FAISS на основе эмбеддингов модели paraphrase-multilingual-MiniLM-L12-v2 для семантического поиска
    """

    os.makedirs(MODELS_DIR, exist_ok=True)

    print('Загрузка статей из:', ARTICLES_FILE)
    df = pd.read_feather(ARTICLES_FILE)

    print('Подготовка текстов...')
    texts = df.apply(get_full_text, axis=1).tolist()
    article_ids = df['article_id'].tolist()

    print('Построение BM25...')
    tokenized_corpus = [tokenize_for_bm25(t, remove_stopwords=remove_stopwords) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    # Сохраняем с именем, зависящим от параметра remove_stopwords
    bm25_path = os.path.join(MODELS_DIR, f'bm25_index_stop_{remove_stopwords}.pkl')
    with open(bm25_path, 'wb') as f:
        pickle.dump(bm25, f)
    print(f'BM25 сохранён в {bm25_path}')

    print('Вычисление эмбеддингов...')
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    texts_for_embedding = [prepare_for_embedding(t) for t in texts]
    embeddings = embed_model.encode(texts_for_embedding, batch_size=8, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)
    np.save(os.path.join(MODELS_DIR, 'article_embeddings.npy'), embeddings)
    print('Эмбеддинги сохранены')

    print('Построение FAISS индекса...')
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    faiss.write_index(index, os.path.join(MODELS_DIR, 'faiss_index.bin'))
    print('FAISS индекс сохранён')

    with open(os.path.join(MODELS_DIR, 'article_ids.pkl'), 'wb') as f:
        pickle.dump(article_ids, f)
    with open(os.path.join(MODELS_DIR, 'article_texts.pkl'), 'wb') as f:
        pickle.dump(texts, f)

    print('Все индексы созданы и сохранены!')


if __name__ == '__main__':
    build_indexes()