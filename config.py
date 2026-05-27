# src/config.py
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "cache"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, CACHE_DIR]:
    dir_path.mkdir(exist_ok=True)

# Model configuration
MODEL_CONFIG = {
    'ticket_classifier': {
        'model_type': 'xgboost',
        'hyperparameters': {
            'n_estimators': 200,
            'max_depth': 7,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
    },
    'priority_predictor': {
        'model_type': 'random_forest',
        'hyperparameters': {
            'n_estimators': 150,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42
        }
    },
    'sentiment_model': {
        'model_type': 'bert',
        'pretrained_model': 'bert-base-multilingual-cased',
        'use_rule_based_fallback': True
    }
}

# NLP configuration
NLP_CONFIG = {
    'max_tokens': 512,
    'batch_size': 32,
    'embedding_model': 'paraphrase-multilingual-MiniLM-L12-v2',
    'topic_count': 10,
    'similarity_threshold': 0.7,
    'tfidf_max_features': 5000,
    'tfidf_ngram_range': (1, 3)
}

# Dashboard configuration
DASHBOARD_CONFIG = {
    'title': "Intelligent IT Support Ticket Analyzer",
    'theme': "dark",
    'refresh_rate': 5,
    'max_tickets_display': 1000,
    'page_title': "IT Ticket Analyzer Pro",
    'page_icon': "🎫"
}

# Dataset column names (adjust based on your CSV)
DATA_COLUMNS = {
    'ticket_id': 'ticket_id',
    'description': 'description',
    'category': 'category',
    'priority': 'priority',
    'created_date': 'created_date',
    'resolution_time': 'resolution_time'
}