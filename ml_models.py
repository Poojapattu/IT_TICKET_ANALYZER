# src/ml_models.py
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Dict, List
import joblib
import warnings
warnings.filterwarnings('ignore')

class TicketClassifier:
    """XGBoost classifier for ticket categorization"""
    
    def __init__(self, model_type='xgboost'):
        self.model_type = model_type
        self.model = None
        
    def train(self, X_train, y_train, hyperparameters):
        """Train ticket classification model"""
        if self.model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=hyperparameters.get('n_estimators', 200),
                max_depth=hyperparameters.get('max_depth', 7),
                learning_rate=hyperparameters.get('learning_rate', 0.1),
                subsample=hyperparameters.get('subsample', 0.8),
                colsample_bytree=hyperparameters.get('colsample_bytree', 0.8),
                random_state=hyperparameters.get('random_state', 42),
                verbosity=0
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=hyperparameters.get('n_estimators', 150),
                max_depth=hyperparameters.get('max_depth', 10),
                random_state=42
            )
        
        self.model.fit(X_train, y_train)
        return self.model
    
    def predict(self, X_test):
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test):
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_test)
        return None

class PriorityPredictor:
    """Random Forest classifier for priority prediction"""
    
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
        
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self.model
    
    def predict(self, X_test):
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test):
        return self.model.predict_proba(X_test)

class SentimentAnalyzer:
    """Rule-based sentiment analyzer"""
    
    def __init__(self):
        self.negative_keywords = [
            'error', 'fail', 'crash', 'broken', 'issue', 'problem',
            'urgent', 'critical', 'emergency', 'down', 'not working',
            'frustrated', 'angry', 'terrible', 'bad'
        ]
        self.positive_keywords = [
            'good', 'great', 'excellent', 'perfect', 'working',
            'fixed', 'resolved', 'thanks', 'appreciate', 'helpful'
        ]
        
    def predict_sentiment(self, texts: List[str]) -> List[str]:
        """Predict sentiment for list of texts"""
        sentiments = []
        
        for text in texts:
            text_lower = text.lower()
            
            neg_count = sum(1 for kw in self.negative_keywords if kw in text_lower)
            pos_count = sum(1 for kw in self.positive_keywords if kw in text_lower)
            
            if neg_count > pos_count:
                sentiments.append('negative')
            elif pos_count > neg_count:
                sentiments.append('positive')
            else:
                sentiments.append('neutral')
        
        return sentiments
    
    def get_sentiment_score(self, text: str) -> float:
        """Get sentiment score between -1 (negative) and 1 (positive)"""
        text_lower = text.lower()
        
        neg_count = sum(1 for kw in self.negative_keywords if kw in text_lower)
        pos_count = sum(1 for kw in self.positive_keywords if kw in text_lower)
        
        total = neg_count + pos_count
        if total == 0:
            return 0
        
        return (pos_count - neg_count) / total

class ModelTrainer:
    """Orchestrate training of all models"""
    
    def __init__(self, nlp_features, config):
        self.nlp_features = nlp_features
        self.config = config
        self.ticket_classifier = None
        self.priority_predictor = None
        self.sentiment_analyzer = None
        self.category_encoder = None
        self.priority_encoder = None
        
    def prepare_features(self, tickets_df):
        """Prepare features for model training"""
        # Create TF-IDF features
        tfidf_features = self.nlp_features.create_tfidf_features(
            tickets_df['processed_text'].tolist()
        )
        
        # Use TF-IDF for priority as well (simpler)
        return tfidf_features, tfidf_features
    
    def encode_labels(self, tickets_df):
        """Encode categorical labels"""
        from sklearn.preprocessing import LabelEncoder
        
        self.category_encoder = LabelEncoder()
        self.priority_encoder = LabelEncoder()
        
        y_category = self.category_encoder.fit_transform(tickets_df['category'])
        y_priority = self.priority_encoder.fit_transform(tickets_df['priority'])
        
        return y_category, y_priority
    
    def train_all_models(self, tickets_df):
        """Train all three models"""
        print("\n" + "="*60)
        print("🤖 TRAINING MACHINE LEARNING MODELS")
        print("="*60)
        
        # Prepare features
        print("\n📊 Preparing features...")
        tfidf_features, _ = self.prepare_features(tickets_df)
        
        # Encode labels
        y_category, y_priority = self.encode_labels(tickets_df)
        
        # Train ticket classifier
        print("\n📚 Training Ticket Classifier (XGBoost)...")
        self.ticket_classifier = TicketClassifier('xgboost')
        
        X_train, X_test, y_train, y_test = train_test_split(
            tfidf_features, y_category, test_size=0.2, random_state=42, stratify=y_category
        )
        
        hyperparams = self.config['MODEL_CONFIG']['ticket_classifier']['hyperparameters']
        self.ticket_classifier.train(X_train, y_train, hyperparams)
        
        # Evaluate classifier
        y_pred = self.ticket_classifier.predict(X_test)
        classifier_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"   ✅ Accuracy: {classifier_accuracy:.2%}")
        print("\n   Classification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=self.category_encoder.classes_))
        
        # Train priority predictor
        print("\n🎯 Training Priority Predictor (Random Forest)...")
        self.priority_predictor = PriorityPredictor()
        
        X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
            tfidf_features, y_priority, test_size=0.2, random_state=42, stratify=y_priority
        )
        
        self.priority_predictor.train(X_train_p, y_train_p)
        
        # Evaluate priority predictor
        y_pred_p = self.priority_predictor.predict(X_test_p)
        priority_accuracy = accuracy_score(y_test_p, y_pred_p)
        
        print(f"   ✅ Accuracy: {priority_accuracy:.2%}")
        print("\n   Classification Report:")
        print(classification_report(y_test_p, y_pred_p,
                                   target_names=self.priority_encoder.classes_))
        
        # Train sentiment analyzer
        print("\n💭 Training Sentiment Analyzer (Rule-based)...")
        self.sentiment_analyzer = SentimentAnalyzer()
        
        # Generate sentiment labels for reference
        sentiments = self.sentiment_analyzer.predict_sentiment(
            tickets_df['normalized_text'].tolist() if 'normalized_text' in tickets_df.columns 
            else tickets_df['processed_text'].tolist()
        )
        tickets_df['sentiment'] = sentiments
        
        sentiment_dist = pd.Series(sentiments).value_counts()
        print(f"   ✅ Sentiment distribution:")
        for sent, count in sentiment_dist.items():
            print(f"      {sent}: {count} ({count/len(sentiments)*100:.1f}%)")
        
        # Return metrics
        return {
            'classifier_accuracy': classifier_accuracy,
            'priority_accuracy': priority_accuracy,
            'total_tickets': len(tickets_df),
            'categories': self.category_encoder.classes_.tolist(),
            'priorities': self.priority_encoder.classes_.tolist()
        }
    
    def save_models(self, path='models/'):
        """Save all trained models"""
        print(f"\n💾 Saving models to {path}...")
        
        # Save classifier
        joblib.dump(self.ticket_classifier, f'{path}/ticket_classifier.pkl')
        print(f"   ✓ ticket_classifier.pkl")
        
        # Save priority predictor
        joblib.dump(self.priority_predictor, f'{path}/priority_predictor.pkl')
        print(f"   ✓ priority_predictor.pkl")
        
        # Save sentiment analyzer
        joblib.dump(self.sentiment_analyzer, f'{path}/sentiment_model.pkl')
        print(f"   ✓ sentiment_model.pkl")
        
        # Save vectorizer
        joblib.dump(self.nlp_features.tfidf_vectorizer, f'{path}/vectorizer.pkl')
        print(f"   ✓ vectorizer.pkl")
        
        # Save encoders
        joblib.dump(self.category_encoder, f'{path}/category_encoder.pkl')
        joblib.dump(self.priority_encoder, f'{path}/priority_encoder.pkl')
        
        print(f"\n✅ All models saved successfully!")
    
    def load_models(self, path='models/'):
        """Load all trained models"""
        print(f"📂 Loading models from {path}...")
        
        self.ticket_classifier = joblib.load(f'{path}/ticket_classifier.pkl')
        self.priority_predictor = joblib.load(f'{path}/priority_predictor.pkl')
        self.sentiment_analyzer = joblib.load(f'{path}/sentiment_model.pkl')
        self.nlp_features.tfidf_vectorizer = joblib.load(f'{path}/vectorizer.pkl')
        self.category_encoder = joblib.load(f'{path}/category_encoder.pkl')
        self.priority_encoder = joblib.load(f'{path}/priority_encoder.pkl')
        
        print(f"✅ Models loaded successfully!")