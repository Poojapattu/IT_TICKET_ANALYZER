# src/data_preprocessing.py
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from typing import List, Dict, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
    
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

class TicketPreprocessor:
    """Complete preprocessing pipeline for IT support tickets"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        print("✅ TicketPreprocessor initialized")
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning"""
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        text = str(text).lower()
        # Remove special characters and numbers (keep letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize_and_lemmatize(self, text: str) -> List[str]:
        """Tokenize and lemmatize text"""
        if not text:
            return []
        
        try:
            tokens = word_tokenize(text)
            # Remove stopwords and lemmatize, keep tokens with length > 2
            tokens = [
                self.lemmatizer.lemmatize(token) 
                for token in tokens 
                if token not in self.stop_words and len(token) > 2
            ]
            return tokens
        except:
            # Fallback: simple split
            return [word for word in text.split() if len(word) > 2]
    
    def extract_entities_simple(self, text: str) -> Dict[str, List[str]]:
        """Simple entity extraction using pattern matching"""
        entities = {
            'error_codes': [],
            'products': [],
            'departments': []
        }
        
        # Pattern matching for error codes (e.g., ERR_123, #1234)
        error_pattern = r'err[_\s]?\w{2,}|#[0-9]+|[A-Z]{2,}[0-9]+'
        error_codes = re.findall(error_pattern, text, re.IGNORECASE)
        entities['error_codes'] = error_codes[:3]
        
        # Common product names
        products = ['outlook', 'excel', 'word', 'windows', 'vpn', 'printer', 
                   'laptop', 'monitor', 'keyboard', 'mouse', 'server']
        found_products = [p for p in products if p in text.lower()]
        entities['products'] = found_products[:3]
        
        return entities
    
    def preprocess_ticket(self, ticket_text: str, ticket_id: str = None) -> Dict:
        """Complete preprocessing pipeline for a single ticket"""
        # Step 1: Clean text
        cleaned = self.clean_text(ticket_text)
        
        # Step 2: Tokenize and lemmatize
        tokens = self.tokenize_and_lemmatize(cleaned)
        
        # Step 3: Extract simple entities
        entities = self.extract_entities_simple(cleaned)
        
        return {
            'original_text': ticket_text,
            'cleaned_text': cleaned,
            'tokens': tokens,
            'entities': entities,
            'processed_text': ' '.join(tokens),
            'token_count': len(tokens),
            'char_count': len(cleaned)
        }
    
    def batch_preprocess(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Preprocess multiple tickets"""
        print(f"📝 Preprocessing {len(df)} tickets...")
        
        processed_data = []
        for idx, row in df.iterrows():
            if idx % 1000 == 0 and idx > 0:
                print(f"   Processed {idx} tickets...")
            
            processed = self.preprocess_ticket(row[text_column], row.get('ticket_id', str(idx)))
            
            # Preserve original columns
            processed['ticket_id'] = row.get('ticket_id', f"TKT{idx:05d}")
            if 'category' in row:
                processed['category'] = row['category']
            if 'priority' in row:
                processed['priority'] = row['priority']
            if 'created_date' in row:
                processed['created_date'] = row['created_date']
            
            processed_data.append(processed)
        
        result_df = pd.DataFrame(processed_data)
        print(f"✅ Preprocessing complete! Processed {len(result_df)} tickets")
        
        return result_df
    
    def get_preprocessing_stats(self, df: pd.DataFrame) -> Dict:
        """Get preprocessing statistics"""
        return {
            'total_tickets': len(df),
            'avg_token_count': df['token_count'].mean(),
            'avg_char_count': df['char_count'].mean(),
            'empty_texts': (df['processed_text'] == '').sum(),
            'unique_tokens': len(set(' '.join(df['tokens'].tolist()).split()))
        }
    
    def load_dataset(self, file_path: str) -> pd.DataFrame:
        """Load dataset with proper Windows path handling"""
        try:
            # Convert string path to Path object for Windows compatibility
            path = Path(file_path)
            
            if not path.exists():
                print(f"⚠️ File not found: {path}")
                return None
            
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(path, encoding=encoding)
                    print(f"✅ Loaded {len(df)} tickets from {path.name} (encoding: {encoding})")
                    return df
                except UnicodeDecodeError:
                    continue
            
            print(f"❌ Could not load file with any encoding")
            return None
            
        except Exception as e:
            print(f"❌ Error loading file: {e}")
            return None