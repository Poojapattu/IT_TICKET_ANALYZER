# run_training.py - Fixed version for your dataset
import pandas as pd
import numpy as np
import re
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 IT SUPPORT TICKET ANALYZER - TRAINING")
print("="*70)

# 1. Load your multilingual dataset
print("\n📂 Step 1: Loading dataset...")

data_dir = Path("data")
df = None
selected_file = None

# Find and load the multilingual dataset
csv_files = list(data_dir.glob("*.csv"))
print(f"   Found {len(csv_files)} CSV files")

# Try to load the largest multilingual dataset
for csv_file in sorted(csv_files, key=lambda x: x.stat().st_size, reverse=True):
    if 'multi-lang' in csv_file.name.lower():
        print(f"   Loading: {csv_file.name}")
        try:
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']:
                try:
                    df = pd.read_csv(csv_file, encoding=encoding)
                    print(f"   ✅ Loaded {len(df)} tickets from {csv_file.name}")
                    print(f"   Columns: {list(df.columns)}")
                    selected_file = csv_file.name
                    break
                except:
                    continue
            if df is not None:
                break
        except Exception as e:
            print(f"   ⚠️ Error: {e}")
            continue

if df is None:
    print("   ❌ Could not load any dataset")
    exit(1)

# 2. Create description from available text columns
print("\n📊 Step 2: Creating ticket descriptions...")

# Check available text columns
text_columns = []
for col in df.columns:
    if df[col].dtype == 'object':
        # Check if column has meaningful text
        sample = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else ""
        if isinstance(sample, str) and len(sample) > 10:
            text_columns.append(col)

print(f"   Available text columns: {text_columns}")

# Create description from available columns
if 'body' in df.columns:
    df['description'] = df['body'].fillna('')
    print("   ✅ Using 'body' column as description")
elif 'subject' in df.columns:
    df['description'] = df['subject'].fillna('')
    print("   ✅ Using 'subject' column as description")
elif text_columns:
    df['description'] = df[text_columns[0]].fillna('')
    print(f"   ✅ Using '{text_columns[0]}' column as description")
else:
    print("   ❌ No text column found!")
    exit(1)

# Combine subject and body if both exist
if 'subject' in df.columns and 'body' in df.columns:
    df['description'] = df['subject'].fillna('') + " " + df['body'].fillna('')
    print("   ✅ Combined 'subject' and 'body' for richer descriptions")

# Check for category column
if 'type' in df.columns:
    df['category'] = df['type']
    print("   ✅ Using 'type' column as category")
elif 'tag_1' in df.columns:
    df['category'] = df['tag_1']
    print("   ✅ Using 'tag_1' column as category")
else:
    print("   ⚠️ No category column found, creating from keywords...")
    # Create categories based on keywords
    categories = ['hardware', 'software', 'network', 'security', 'authentication']
    def assign_category(text):
        text_lower = str(text).lower()
        if any(w in text_lower for w in ['computer', 'laptop', 'monitor', 'printer', 'hardware']):
            return 'hardware'
        elif any(w in text_lower for w in ['software', 'application', 'program', 'excel', 'word']):
            return 'software'
        elif any(w in text_lower for w in ['network', 'vpn', 'wifi', 'internet', 'connection']):
            return 'network'
        elif any(w in text_lower for w in ['security', 'password', 'login', 'authentication', 'access']):
            return 'security'
        else:
            return 'software'
    
    df['category'] = df['description'].apply(assign_category)
    print("   ✅ Created categories from text")

# Check for priority column
if 'priority' in df.columns:
    print("   ✅ Using existing priority column")
    # Standardize priority values
    priority_map = {'1': 'high', '2': 'medium', '3': 'low', 
                    'high': 'high', 'medium': 'medium', 'low': 'low',
                    'High': 'high', 'Medium': 'medium', 'Low': 'low',
                    'critical': 'critical', 'Critical': 'critical'}
    df['priority'] = df['priority'].astype(str).map(priority_map).fillna('medium')
else:
    print("   ⚠️ No priority column found, creating from text...")
    def assign_priority(text):
        text_lower = str(text).lower()
        if any(w in text_lower for w in ['urgent', 'critical', 'emergency', 'asap']):
            return 'critical'
        elif any(w in text_lower for w in ['important', 'high']):
            return 'high'
        elif any(w in text_lower for w in ['low', 'minor']):
            return 'low'
        else:
            return 'medium'
    
    df['priority'] = df['description'].apply(assign_priority)
    print("   ✅ Created priorities from text")

# Remove rows with empty descriptions
df = df[df['description'].notna()]
df = df[df['description'].astype(str).str.len() > 10]
print(f"\n   Final dataset: {len(df)} tickets after cleaning")

# Display sample
print(f"\n   Sample ticket:")
print(f"   Description: {df['description'].iloc[0][:100]}...")
print(f"   Category: {df['category'].iloc[0]}")
print(f"   Priority: {df['priority'].iloc[0]}")

# 3. Text preprocessing
print("\n🔧 Step 3: Text Preprocessing")

def clean_text(text):
    """Clean and normalize text"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    # Keep letters, spaces, and important punctuation
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['cleaned_text'] = df['description'].apply(clean_text)
df['text_length'] = df['cleaned_text'].str.len()

# Filter out empty or too short texts
df = df[df['cleaned_text'].str.len() > 10]
df = df[df['cleaned_text'].str.split().str.len() > 2]

print(f"   ✅ Preprocessed {len(df)} valid tickets")
print(f"   Average text length: {df['text_length'].mean():.0f} characters")
print(f"   Average word count: {df['cleaned_text'].str.split().str.len().mean():.0f} words")

# 4. Create TF-IDF features with adjusted parameters
print("\n🔧 Step 4: Creating TF-IDF Features")

# Adjust parameters to handle small texts
vectorizer = TfidfVectorizer(
    max_features=2000,  # Reduced from 5000
    ngram_range=(1, 2),  # Reduced from (1,3)
    min_df=1,  # Changed from 2 to 1
    max_df=0.95,
    stop_words='english'  # Add English stopwords
)

X = vectorizer.fit_transform(df['cleaned_text'])
print(f"   ✅ Created {X.shape[1]} features from {X.shape[0]} samples")

# Check if we have enough features
if X.shape[1] < 10:
    print("   ⚠️ Very few features created, adjusting parameters...")
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 1),
        min_df=1,
        max_df=1.0
    )
    X = vectorizer.fit_transform(df['cleaned_text'])
    print(f"   ✅ Created {X.shape[1]} features")

# 5. Encode labels
print("\n🏷️ Step 5: Encoding Labels")

cat_encoder = LabelEncoder()
pri_encoder = LabelEncoder()

y_category = cat_encoder.fit_transform(df['category'])
y_priority = pri_encoder.fit_transform(df['priority'])

print(f"   Categories: {list(cat_encoder.classes_)}")
print(f"   Priorities: {list(pri_encoder.classes_)}")

# Check class distribution
print(f"\n   Category distribution:")
print(df['category'].value_counts())
print(f"\n   Priority distribution:")
print(df['priority'].value_counts())

# 6. Train Ticket Classifier
print("\n🤖 Step 6: Training Ticket Classifier")

# Use stratify only if enough samples per class
min_class_size = min(df['category'].value_counts())
if min_class_size < 2:
    print("   ⚠️ Some categories have very few samples, skipping stratification")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42, stratify=y_category
    )

classifier = RandomForestClassifier(
    n_estimators=100,  # Reduced from 200
    max_depth=10,      # Reduced from 15
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
classifier_accuracy = accuracy_score(y_test, y_pred)

print(f"   ✅ Accuracy: {classifier_accuracy:.2%}")

if len(cat_encoder.classes_) <= 10:  # Only show if not too many classes
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=cat_encoder.classes_))

# 7. Train Priority Predictor
print("\n🎯 Step 7: Training Priority Predictor")

min_priority_size = min(df['priority'].value_counts())
if min_priority_size < 2:
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X, y_priority, test_size=0.2, random_state=42
    )
else:
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X, y_priority, test_size=0.2, random_state=42, stratify=y_priority
    )

priority_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=4,
    random_state=42,
    n_jobs=-1
)

priority_model.fit(X_train_p, y_train_p)
y_pred_p = priority_model.predict(X_test_p)
priority_accuracy = accuracy_score(y_test_p, y_pred_p)

print(f"   ✅ Accuracy: {priority_accuracy:.2%}")

if len(pri_encoder.classes_) <= 5:
    print(f"\n   Classification Report:")
    print(classification_report(y_test_p, y_pred_p, target_names=pri_encoder.classes_))

# 8. Create Sentiment Analyzer
print("\n💭 Step 8: Creating Sentiment Analyzer")

sentiment_keywords = {
    'negative': [
        'error', 'fail', 'crash', 'broken', 'issue', 'problem', 'urgent', 'critical',
        'emergency', 'down', 'not working', 'frustrated', 'angry', 'terrible', 'bad',
        'cannot', 'unable', 'failed', 'error'
    ],
    'positive': [
        'good', 'great', 'excellent', 'perfect', 'working', 'fixed', 'resolved',
        'thanks', 'appreciate', 'helpful', 'awesome', 'wonderful', 'solved'
    ]
}

def analyze_sentiment(text):
    """Analyze sentiment of text"""
    text_lower = str(text).lower()
    neg_score = sum(1 for kw in sentiment_keywords['negative'] if kw in text_lower)
    pos_score = sum(1 for kw in sentiment_keywords['positive'] if kw in text_lower)
    
    if neg_score > pos_score:
        return 'negative'
    elif pos_score > neg_score:
        return 'positive'
    else:
        return 'neutral'

df['sentiment'] = df['description'].apply(analyze_sentiment)
sentiment_dist = df['sentiment'].value_counts()

print(f"   ✅ Sentiment distribution:")
for sentiment, count in sentiment_dist.items():
    print(f"      {sentiment}: {count} ({count/len(df)*100:.1f}%)")

# 9. Save all models
print("\n💾 Step 9: Saving Models")

models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

# Save models
joblib.dump(classifier, models_dir / 'ticket_classifier.pkl')
joblib.dump(priority_model, models_dir / 'priority_predictor.pkl')
joblib.dump(sentiment_keywords, models_dir / 'sentiment_model.pkl')
joblib.dump(vectorizer, models_dir / 'vectorizer.pkl')
joblib.dump(cat_encoder, models_dir / 'category_encoder.pkl')
joblib.dump(pri_encoder, models_dir / 'priority_encoder.pkl')

print(f"   ✅ Saved to {models_dir}/")
print("      • ticket_classifier.pkl")
print("      • priority_predictor.pkl")
print("      • sentiment_model.pkl")
print("      • vectorizer.pkl")
print("      • category_encoder.pkl")
print("      • priority_encoder.pkl")

# 10. Save processed data
print("\n💾 Step 10: Saving Processed Data")

processed_path = Path("data") / "processed_tickets.csv"
df.to_csv(processed_path, index=False)
print(f"   ✅ Saved to {processed_path}")

# 11. Create a test function
print("\n🔍 Step 11: Testing the Model")

def predict_ticket(description):
    """Predict category, priority, and sentiment for a ticket"""
    # Clean text
    cleaned = clean_text(description)
    
    # Vectorize
    features = vectorizer.transform([cleaned])
    
    # Predict
    cat_pred = classifier.predict(features)[0]
    pri_pred = priority_model.predict(features)[0]
    sentiment = analyze_sentiment(description)
    
    # Decode
    category = cat_encoder.inverse_transform([cat_pred])[0]
    priority = pri_encoder.inverse_transform([pri_pred])[0]
    
    return {
        'category': category,
        'priority': priority,
        'sentiment': sentiment,
        'description': description
    }

# Test with different tickets
test_tickets = [
    "My computer won't turn on and I have an important meeting in 30 minutes!",
    "VPN connection keeps dropping every 5 minutes, cannot work remotely",
    "Need to install Adobe Photoshop on my work computer",
    "Received a suspicious email with a weird attachment"
]

print("\n   Test Results:")
for ticket in test_tickets:
    result = predict_ticket(ticket)
    print(f"\n   Ticket: {ticket[:60]}...")
    print(f"   → Category: {result['category']}, Priority: {result['priority']}, Sentiment: {result['sentiment']}")

# 12. Final Report
print("\n" + "="*70)
print("🎉 TRAINING COMPLETE!")
print("="*70)
print(f"\n📊 Model Performance Summary:")
print(f"   ✅ Ticket Classifier:  {classifier_accuracy:.2%}")
print(f"   ✅ Priority Predictor: {priority_accuracy:.2%}")
print(f"   ✅ Sentiment Analyzer: Rule-based")

print(f"\n📁 Models saved in 'models/' directory")
print(f"   Total models saved: 6")

print(f"\n📊 Processed data saved in 'data/processed_tickets.csv'")
print(f"   Total tickets processed: {len(df)}")

print(f"\n🚀 To launch the dashboard, run:")
print("   streamlit run src/app.py")

print("\n" + "="*70)