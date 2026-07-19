import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from src.config import MODELS_DIR, CROSS_ENCODER_MODEL, EMBEDDING_MODEL
from src.preprocess import tokenize_for_bm25, prepare_for_embedding


class ArticleSearcher:

    def __init__(self, alpha=0.5, top_k_cand=150, use_cross_encoder=True, remove_stopwords=True):

        # Загружаем индексы
        print('Загрузка индексов...')
        bm25_path = os.path.join(MODELS_DIR, f'bm25_index_stop_{remove_stopwords}.pkl')
        if not os.path.exists(bm25_path):
            raise FileNotFoundError(f'BM25 индекс для remove_stopwords={remove_stopwords} не найден. Запустите build_indexes.')
        with open(bm25_path, 'rb') as f:
            self.bm25 = pickle.load(f)
        self.embeddings = np.load(os.path.join(MODELS_DIR, 'article_embeddings.npy'))
        self.faiss_index = faiss.read_index(os.path.join(MODELS_DIR, 'faiss_index.bin'))
        with open(os.path.join(MODELS_DIR, 'article_ids.pkl'), 'rb') as f:
            self.article_ids = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'article_texts.pkl'), 'rb') as f:
            self.article_texts = pickle.load(f)

        # Инициализируем модели
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL) if use_cross_encoder else None

        self.alpha = alpha
        self.top_k_cand = top_k_cand
        self.remove_stopwords = remove_stopwords
        self.id_to_text = dict(zip(self.article_ids, self.article_texts))  # сопоставляем id и тексты
        print(f'Готово! (alpha={alpha}, top_k={top_k_cand}, stopwords={remove_stopwords})')


    def get_hybrid_scores(self, query):
        """Извлекаем топ k кандидатов уникальных ID статей, объединяя результаты BM25 и Faiss"""

        # BM25
        tokenized_query = tokenize_for_bm25(query, remove_stopwords=self.remove_stopwords)  # лемматизируем (токенизируем) запрос
        bm25_scores = self.bm25.get_scores(tokenized_query)  # получаем массив оценок для всех статей

        # Faiss
        query_emb = self.embed_model.encode([prepare_for_embedding(query)], convert_to_numpy=True).astype(np.float32)  # преобразуем запрос в эмбеддинг с помощью той же модели
        faiss.normalize_L2(query_emb)  # нормализация
        emb_scores, _ = self.faiss_index.search(query_emb, len(self.article_ids))  # поиск в faiss, получаем косинусные расстояния
        emb_scores = emb_scores[0]  # вытаскиваем скоры из массива

        # Используем нормализацию MinMax для приведения обеих оценок к диапазону [0, 1]
        # Т.к. BM25 и эмбеддинг-оценки имеют разные шкалы
        bm25_scaled = np.zeros_like(bm25_scores, dtype=np.float32)
        emb_scaled = np.zeros_like(emb_scores, dtype=np.float32)

        # проверяем, что не все оценки одинаковые
        if bm25_scores.max() > bm25_scores.min():
            bm25_scaled = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min())
        if emb_scores.max() > emb_scores.min():
            emb_scaled = (emb_scores - emb_scores.min()) / (emb_scores.max() - emb_scores.min())

        hybrid = self.alpha * bm25_scaled + (1 - self.alpha) * emb_scaled  # итоговый скор - это линейная комбинация с коэффициентом alpha
        return hybrid


    def get_candidates(self, query):
        """Выбираем по гибридным скорам топ К кандидатов"""
        hybrid_scores = self.get_hybrid_scores(query)
        top_idx = np.argsort(hybrid_scores)[-self.top_k_cand:][::-1]  # сортируем и выбираем топ К
        candidate_ids = [self.article_ids[i] for i in top_idx]
        return candidate_ids  # возвращаем список ID кандидатов


    def rerank_with_cross_encoder(self, query, candidate_ids):
        """Переранжируем, используя кросс-энкодер"""
        if not candidate_ids or self.cross_encoder is None:
            return candidate_ids  # если список кандидатов пуст или не используем кросс-энкодер, возвращаем как есть

        texts = [self.id_to_text.get(id, '') for id in candidate_ids]  # получаем тексты для каждого ID кандидата из словаря
        pairs = [[query, text] for text in texts if text]  # составляем пары запрос-текст
        if not pairs:
            return candidate_ids
        scores = self.cross_encoder.predict(pairs, batch_size=32)  # возвращаем скоры, показывающие релевантность каждой пары

        sorted_idx = np.argsort(scores)[::-1]
        reranked = [candidate_ids[i] for i in sorted_idx if i < len(candidate_ids)]  # формируем новый список ID в порядке убывания нового скора
        return reranked


    def search(self, query, top_n=10):
        """Возвращаем финальный список наиболее подходящих статей"""
        candidates = self.get_candidates(query)
        if self.cross_encoder is not None:
            candidates = self.rerank_with_cross_encoder(query, candidates)
        return candidates[:top_n]