# training_models.py
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from src.config import MODEL_CONFIG, NLP_CONFIG
from src.data_preprocessing import TicketPreprocessor
from src.nlp_pipeline import AdvancedNLPFeatures
from src.ml_models import ModelTrainer

def create_sample_dataset(n_samples=3000):
    """Create sample dataset for demonstration"""
    print(f"\n📊 Creating sample dataset with {n_samples} tickets...")
    
    categories = ['hardware', 'software', 'network', 'security', 'authentication']
    priorities = ['low', 'medium', 'high', 'critical']
    
    templates = {
        'hardware': [
            "Computer won't boot up", "Monitor not displaying", "Keyboard not working",
            "Printer offline", "Laptop overheating", "Battery not charging",
            "USB port not working", "Fan making noise", "Screen flickering"
        ],
        'software': [
            "Application crashing frequently", "Software installation failed",
            "Microsoft Office not responding", "Browser freezing", "Email sync issue",
            "Operating system update failed", "PDF won't open", "Excel formula error"
        ],
        'network': [
            "VPN connection dropping", "WiFi signal weak", "Internet speed slow",
            "Cannot access network drive", "DNS resolution failed",
            "Network printer offline", "Connection timeout"
        ],
        'security': [
            "Phishing email received", "Unauthorized login attempt",
            "Password expired", "MFA not working", "Suspicious activity detected",
            "Virus detected", "Security patch failed"
        ],
        'authentication': [
            "Cannot login to portal", "Account locked", "SSO failing",
            "Access denied to folder", "Permission error",
            "Two-factor authentication issue", "Password reset required"
        ]
    }
    
    data = []
    for i in range(n_samples):
        category = np.random.choice(categories, p=[0.2, 0.35, 0.2, 0.15, 0.1])
        description = np.random.choice(templates[category])
        
        # Add urgency words sometimes
        if np.random.random() < 0.3:
            urgency = np.random.choice(['URGENT: ', 'Critical: ', 'Emergency: '])
            description = urgency + description
        
        # Determine priority
        if 'urgent' in description.lower() or 'critical' in description.lower():
            priority = np.random.choice(['high', 'critical'], p=[0.6, 0.4])
        else:
            priority = np.random.choice(priorities, p=[0.2, 0.5, 0.2, 0.1])
        
        data.append({
            'ticket_id': f'TKT{i+1:05d}',
            'description': description,
            'category': category,
            'priority': priority,
            'created_date': pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(1, 365))
        })
    
    df = pd.DataFrame(data)
    print(f"✅ Created {len(df)} tickets")
    print(f"\n📊 Category distribution:")
    print(df['category'].value_counts())
    print(f"\n📊 Priority distribution:")
    print(df['priority'].value_counts())
    
    return df

def load_multilingual_dataset():
    """Load your multilingual dataset with proper path handling"""
    data_dir = Path(__file__).parent / "data"
    
    # Look for CSV files in data directory
    csv_files = list(data_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"⚠️ No CSV files found in {data_dir}")
        return None
    
    print(f"\n📂 Found {len(csv_files)} CSV files in data directory:")
    for f in csv_files:
        print(f"   • {f.name}")
    
    # Try to load the multilingual dataset
    preprocessor = TicketPreprocessor()
    
    for csv_file in csv_files:
        if 'multi-lang' in csv_file.name.lower():
            print(f"\n📖 Loading {csv_file.name}...")
            df = preprocessor.load_dataset(str(csv_file))
            if df is not None:
                return df
    
    # If no multilingual dataset found, load first CSV
    print(f"\n📖 Loading {csv_files[0].name}...")
    preprocessor = TicketPreprocessor()
    df = preprocessor.load_dataset(str(csv_files[0]))
    
    return df

def main():
    """Main training function"""
    print("="*70)
    print("🚀 IT SUPPORT TICKET ANALYZER - MODEL TRAINING")
    print("="*70)
    
    # 1. Load your multilingual dataset or create sample
    print("\n📂 Step 1: Loading dataset...")
    
    # Try to load your existing dataset
    df = load_multilingual_dataset()
    
    if df is None:
        print("\n⚠️ No dataset found. Creating sample dataset...")
        df = create_sample_dataset(3000)
        
        # Save for future use
        data_path = Path(__file__).parent / "data" / "sample_tickets.csv"
        data_path.parent.mkdir(exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"💾 Saved dataset to {data_path}")
    else:
        print(f"✅ Successfully loaded {len(df)} tickets")
        
        # Check required columns
        required_cols = ['description']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"⚠️ Missing columns: {missing_cols}")
            print("Creating sample dataset instead...")
            df = create_sample_dataset(3000)
    
    # Ensure required columns exist
    if 'category' not in df.columns:
        print("⚠️ 'category' column not found. Adding default categories...")
        categories = ['hardware', 'software', 'network', 'security', 'authentication']
        df['category'] = np.random.choice(categories, len(df))
    
    if 'priority' not in df.columns:
        print("⚠️ 'priority' column not found. Adding default priorities...")
        priorities = ['low', 'medium', 'high']
        df['priority'] = np.random.choice(priorities, len(df), p=[0.3, 0.5, 0.2])
    
    # 2. Preprocess tickets
    print("\n🔧 Step 2: Preprocessing tickets...")
    preprocessor = TicketPreprocessor()
    processed_df = preprocessor.batch_preprocess(df, 'description')
    
    # 3. Initialize NLP features
    print("\n🧠 Step 3: Initializing NLP pipeline...")
    
    # Create config class
    class Config:
        NLP_CONFIG = NLP_CONFIG
        MODEL_CONFIG = MODEL_CONFIG
    
    nlp_features = AdvancedNLPFeatures(Config())
    
    # 4. Train models
    print("\n🤖 Step 4: Training ML models...")
    trainer = ModelTrainer(nlp_features, Config())
    metrics = trainer.train_all_models(processed_df)
    
    # 5. Save models
    print("\n💾 Step 5: Saving models...")
    models_path = Path(__file__).parent / "models"
    models_path.mkdir(exist_ok=True)
    trainer.save_models(str(models_path) + '/')
    
    # 6. Save preprocessed data
    processed_path = Path(__file__).parent / "data" / "processed_tickets.csv"
    processed_df.to_csv(processed_path, index=False)
    print(f"\n💾 Saved preprocessed data to {processed_path}")
    
    # 7. Save preprocessor for later use
    import joblib
    joblib.dump(preprocessor, models_path / 'preprocessor.pkl')
    print(f"💾 Saved preprocessor to {models_path / 'preprocessor.pkl'}")
    
    # 8. Final report
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f"\n📊 Final Metrics:")
    print(f"   • Ticket Classifier:  {metrics['classifier_accuracy']:.2%}")
    print(f"   • Priority Predictor: {metrics['priority_accuracy']:.2%}")
    print(f"\n📁 Models saved in 'models/' directory:")
    print("   • ticket_classifier.pkl")
    print("   • priority_predictor.pkl")
    print("   • sentiment_model.pkl")
    print("   • vectorizer.pkl")
    print("   • category_encoder.pkl")
    print("   • priority_encoder.pkl")
    print("   • preprocessor.pkl")
    
    print("\n🚀 To launch the dashboard, run:")
    print("   streamlit run src/app.py")
    print("="*70)

if __name__ == "__main__":
    main()