# src/nlp_pipeline.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Tuple, Dict
import joblib

class AdvancedNLPFeatures:
    """Advanced NLP feature extraction for tickets"""
    
    def __init__(self, config):
        self.config = config
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=config['NLP_CONFIG']['tfidf_max_features'],
            ngram_range=config['NLP_CONFIG']['tfidf_ngram_range'],
            min_df=2,
            max_df=0.95
        )
        self.lda_model = None
        print("✅ AdvancedNLPFeatures initialized")
    
    def create_tfidf_features(self, texts: List[str]) -> np.ndarray:
        """Create TF-IDF features"""
        print(f"   Creating TF-IDF features from {len(texts)} documents...")
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        print(f"   Generated {tfidf_matrix.shape[1]} features")
        return tfidf_matrix
    
    def create_sentence_embeddings_simple(self, texts: List[str]) -> np.ndarray:
        """
        Simple sentence embeddings using TF-IDF weighted average
        (Fallback when transformer models are not available)
        """
        from sklearn.decomposition import TruncatedSVD
        
        # Use TF-IDF as features
        tfidf_matrix = self.create_tfidf_features(texts)
        
        # Reduce dimensionality to 100 dimensions
        svd = TruncatedSVD(n_components=100, random_state=42)
        embeddings = svd.fit_transform(tfidf_matrix)
        
        return embeddings
    
    def topic_modeling(self, tfidf_matrix: np.ndarray, n_topics: int = 10) -> Tuple:
        """Perform topic modeling using LDA"""
        print(f"   Performing topic modeling with {n_topics} topics...")
        
        self.lda_model = LatentDirichletAllocation(
            n_components=n_topics, 
            random_state=42,
            max_iter=100
        )
        topic_distributions = self.lda_model.fit_transform(tfidf_matrix)
        
        # Get top words for each topic
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_words_idx = topic.argsort()[:-11:-1]
            top_words = [feature_names[i] for i in top_words_idx]
            topics.append({
                'topic_id': topic_idx,
                'top_words': top_words,
                'weight': float(topic.mean())
            })
        
        print(f"   Identified {len(topics)} topics")
        return topic_distributions, topics
    
    def semantic_similarity_search(self, query: str, tickets: List[str], 
                                  top_k: int = 5) -> List[Dict]:
        """Find semantically similar tickets using TF-IDF"""
        # Transform query and all tickets
        query_tfidf = self.tfidf_vectorizer.transform([query])
        tickets_tfidf = self.tfidf_vectorizer.transform(tickets)
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_tfidf, tickets_tfidf)[0]
        
        # Get top k similar tickets
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:  # Only include if similarity > threshold
                results.append({
                    'ticket_text': tickets[idx],
                    'similarity_score': float(similarities[idx]),
                    'index': int(idx)
                })
        
        return results
    
    def generate_summary(self, ticket_text: str, max_length: int = 150) -> str:
        """Generate simple extractive summary"""
        if len(ticket_text) <= max_length:
            return ticket_text
        
        # Split into sentences
        sentences = ticket_text.split('. ')
        if len(sentences) <= 2:
            return ticket_text[:max_length] + "..."
        
        # Score sentences based on length and position
        scores = []
        for i, sent in enumerate(sentences):
            # Bias towards first 2 sentences and sentences with key terms
            score = len(sent.split())
            if i < 2:
                score *= 1.5
            if any(word in sent.lower() for word in ['error', 'issue', 'problem', 'urgent']):
                score *= 1.3
            scores.append(score)
        
        # Select top sentences
        top_indices = np.argsort(scores)[-2:]
        summary = '. '.join([sentences[i] for i in sorted(top_indices)])
        
        if len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        return summary
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """Extract important keywords using TF-IDF"""
        # Fit on single document
        temp_vectorizer = TfidfVectorizer(max_features=50, ngram_range=(1, 2))
        tfidf_matrix = temp_vectorizer.fit_transform([text])
        
        feature_names = temp_vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray()[0]
        
        # Get top keywords
        top_indices = scores.argsort()[-top_k:][::-1]
        keywords = [feature_names[i] for i in top_indices if scores[i] > 0]
        
        return keywords
    
    def get_feature_importance(self) -> List[Tuple[str, float]]:
        """Get feature importance from TF-IDF"""
        if hasattr(self.tfidf_vectorizer, 'idf_'):
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            idf_scores = self.tfidf_vectorizer.idf_
            
            # Get top features by IDF
            top_indices = idf_scores.argsort()[-20:][::-1]
            important_features = [
                (feature_names[i], float(idf_scores[i])) 
                for i in top_indices
            ]
            return important_features
        return []