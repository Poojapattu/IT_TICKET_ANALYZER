# setup.sh
#!/bin/bash

echo "Setting up IT Support Ticket Analyzer..."

# Create directories
mkdir -p models data

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

# Train models
python train_models.py

# Run dashboard
streamlit run app_enhanced.py