import re
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
# from nltk.stem.snowball import SnowballStemmer


# stemmer = SnowballStemmer("russian")
nltk.download('punkt_tab')
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('russian'))


def clean_html(text_html):
    """Извлекаем чистый текст из html"""
    if not isinstance(text_html, str):
        return ''
    soup = BeautifulSoup(text_html, 'lxml')
    for script in soup(['script', 'style']):
        script.decompose()
    text = soup.get_text(separator=' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_full_text(row):
    """Объединяем title и очищенный body"""
    title = row['title'] if isinstance(row['title'], str) else ''
    body = clean_html(row['body']) if isinstance(row['body'], str) else ''
    full = (title + ' ') * 3 + body
    return full


def tokenize_for_bm25(text, remove_stopwords=False):
    """Возвращаем список токенов"""
    text = text.lower()
    text = re.sub(r'[^а-яa-z0-9\s]', ' ', text)
    tokens = word_tokenize(text, language='russian')
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    else:
        tokens = [t for t in tokens if len(t) > 1]
    return tokens


def prepare_for_embedding(text):
    """Базовая подготовка без удаления знаков (для моделей без префиксов)"""
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

#
# def lemmatize_text(text, remove_stopwords=False):
#     """Лемматизируем текст"""
#     text = text.lower()
#     text = re.sub(r'[^а-яa-z0-9\s]', ' ', text)
#     tokens = word_tokenize(text, language='russian')
#
#     lemmas = []
#     for token in tokens:
#         if len(token) <= 1:
#             continue
#         if remove_stopwords and token in STOPWORDS:
#             continue
#         lemma = mystem.lemmatize(token)[0]
#         lemmas.append(lemma)
#
#     return lemmas
#
#
# def stem_text(text, remove_stopwords=False):
#     text = text.lower()
#     text = re.sub(r'[^а-яa-z0-9\s]', ' ', text)
#     tokens = word_tokenize(text, language='russian')
#     stems = []
#     for token in tokens:
#         if len(token) <= 1:
#             continue
#         if remove_stopwords and token in STOPWORDS:
#             continue
#         stem = stemmer.stem(token)
#         stems.append(stem)
#     return stems


# def prepare_document_for_embedding(text):
#     """Подготовка текста документа для E5 модели с префиксом passage"""
#     if not isinstance(text, str):
#         return ''
#     text = text.lower()
#     text = re.sub(r'\s+', ' ', text).strip()
#     return 'passage: ' + text
#
# def prepare_query_for_embedding(text):
#     """Подготовка запроса для E5 модели с префиксом query"""
#     if not isinstance(text, str):
#         return ''
#     text = text.lower()
#     text = re.sub(r'\s+', ' ', text).strip()
#     return 'query: ' + text