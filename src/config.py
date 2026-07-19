import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

ARTICLES_FILE = os.path.join(DATA_DIR, 'articles.f')
CALIBRATION_FILE = os.path.join(DATA_DIR, 'calibration.f')
TEST_FILE = os.path.join(DATA_DIR, 'test.f')

# Параметры по умолчанию
CROSS_ENCODER_MODEL = 'DiTy/cross-encoder-russian-msmarco'
EMBEDDING_MODEL = 'intfloat/multilingual-e5-small'

# Параметры для перебора
ALPHA_VALUES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
TOP_K_VALUES = [50, 100, 200]
USE_STOPWORDS = [True, False]