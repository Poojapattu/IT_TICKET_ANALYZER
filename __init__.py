# src/__init__.py
"""IT Support Ticket Analyzer - Intelligent NLP-powered Helpdesk Automation"""

__version__ = "1.0.0"
__author__ = "Your Name"

# Import modules
from src.config import MODEL_CONFIG, NLP_CONFIG
from src.data_preprocessing import TicketPreprocessor
from src.nlp_pipeline import AdvancedNLPFeatures
from src.ml_models import ModelTrainer, TicketClassifier, PriorityPredictor, SentimentAnalyzer
from src.analytics import TicketAnalytics
from src.visualization import AdvancedVisualizations

__all__ = [
    'MODEL_CONFIG',
    'NLP_CONFIG', 
    'TicketPreprocessor',
    'AdvancedNLPFeatures',
    'ModelTrainer',
    'TicketClassifier',
    'PriorityPredictor',
    'SentimentAnalyzer',
    'TicketAnalytics',
    'AdvancedVisualizations'
]