# app.py - Complete working dashboard
import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="IT Support Ticket Analyzer",
    page_icon="🎫",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .prediction-box {
        background-color: #e3f2fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    """Load all trained models"""
    models_dir = Path("models")
    
    try:
        models = {
            'classifier': joblib.load(models_dir / 'ticket_classifier.pkl'),
            'priority': joblib.load(models_dir / 'priority_predictor.pkl'),
            'vectorizer': joblib.load(models_dir / 'vectorizer.pkl'),
            'cat_encoder': joblib.load(models_dir / 'category_encoder.pkl'),
            'pri_encoder': joblib.load(models_dir / 'priority_encoder.pkl'),
            'sentiment_keywords': joblib.load(models_dir / 'sentiment_model.pkl')
        }
        return models
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

# Load data
@st.cache_data
def load_data():
    """Load processed tickets"""
    data_path = Path("data/processed_tickets.csv")
    if data_path.exists():
        df = pd.read_csv(data_path)
        return df
    return None

# Text cleaning function
def clean_text(text):
    """Clean and normalize text"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Sentiment analysis
def analyze_sentiment(text, sentiment_keywords):
    """Analyze sentiment of text"""
    text_lower = str(text).lower()
    neg_score = sum(1 for kw in sentiment_keywords['negative'] if kw in text_lower)
    pos_score = sum(1 for kw in sentiment_keywords['positive'] if kw in text_lower)
    
    if neg_score > pos_score:
        return 'negative', '😞', '#FF6B6B'
    elif pos_score > neg_score:
        return 'positive', '😊', '#4ECDC4'
    else:
        return 'neutral', '😐', '#95A5A6'

# Prediction function
def predict_ticket(description, models):
    """Predict category, priority, and sentiment"""
    # Clean text
    cleaned = clean_text(description)
    
    # Vectorize
    features = models['vectorizer'].transform([cleaned])
    
    # Predict
    cat_pred = models['classifier'].predict(features)[0]
    pri_pred = models['priority'].predict(features)[0]
    
    # Decode
    category = models['cat_encoder'].inverse_transform([cat_pred])[0]
    priority = models['pri_encoder'].inverse_transform([pri_pred])[0]
    
    # Get probabilities
    cat_proba = models['classifier'].predict_proba(features)[0]
    cat_confidence = max(cat_proba)
    
    # Sentiment
    sentiment, sentiment_icon, sentiment_color = analyze_sentiment(
        description, models['sentiment_keywords']
    )
    
    return {
        'category': category,
        'priority': priority,
        'sentiment': sentiment,
        'sentiment_icon': sentiment_icon,
        'sentiment_color': sentiment_color,
        'confidence': cat_confidence,
        'description': description
    }

# Main app
def main():
    st.markdown('<h1 class="main-header">🎫 Intelligent IT Support Ticket Analyzer</h1>', 
                unsafe_allow_html=True)
    
    # Load models and data
    with st.spinner("Loading models and data..."):
        models = load_models()
        df = load_data()
    
    if models is None:
        st.error("Failed to load models. Please run training first.")
        st.info("Run: python run_training.py")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Dashboard Controls")
        
        if df is not None:
            st.subheader("Filters")
            
            # Category filter
            categories = ['All'] + sorted(df['category'].unique().tolist())
            selected_category = st.selectbox("Category", categories)
            
            # Priority filter
            priorities = ['All'] + sorted(df['priority'].unique().tolist())
            selected_priority = st.selectbox("Priority", priorities)
            
            st.markdown("---")
            
            # Stats
            st.subheader("📈 Quick Stats")
            st.metric("Total Tickets", len(df))
            st.metric("Categories", df['category'].nunique())
            if 'sentiment' in df.columns:
                st.metric("Negative Sentiment", len(df[df['sentiment'] == 'negative']))
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Live Analysis", "📊 Analytics Dashboard", "📁 Ticket Explorer"])
    
    with tab1:
        st.subheader("🔍 Real-time Ticket Analysis")
        st.markdown("Enter a ticket description and get instant AI-powered analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            ticket_text = st.text_area(
                "Ticket Description:",
                height=200,
                placeholder="Example: My computer won't turn on and I have an important meeting in 30 minutes!",
                help="Describe the IT issue you're experiencing"
            )
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
            with col_btn2:
                analyze_btn = st.button("🔮 Analyze Ticket", type="primary", use_container_width=True)
        
        with col2:
            st.markdown("### 💡 Example Tickets")
            examples = [
                "My laptop screen is flickering and showing lines",
                "Cannot connect to VPN from home office",
                "Email server is down for last 2 hours",
                "Received suspicious phishing email"
            ]
            for example in examples:
                if st.button(f"📝 {example[:30]}...", key=example):
                    ticket_text = example
                    analyze_btn = True
        
        if analyze_btn and ticket_text:
            with st.spinner("Analyzing ticket..."):
                result = predict_ticket(ticket_text, models)
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Analysis Results")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>🏷️ Category</h3>
                        <h2>{result['category']}</h2>
                        <p>Confidence: {result['confidence']:.1%}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    priority_color = "🔴" if result['priority'] == 'high' else "🟡" if result['priority'] == 'medium' else "🟢"
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>⚡ Priority</h3>
                        <h2>{priority_color} {result['priority'].upper()}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>💭 Sentiment</h3>
                        <h2>{result['sentiment_icon']} {result['sentiment'].title()}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>🎯 Action</h3>
                        <h2>Assign Now</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Recommendations
                st.markdown("---")
                st.subheader("💡 Smart Recommendations")
                
                recs = []
                if result['priority'] == 'high':
                    recs.append("🚨 High priority detected - Immediate attention required")
                if result['category'] in ['Incident', 'Problem']:
                    recs.append("📋 Log as Incident - Follow ITIL process")
                if result['sentiment'] == 'negative':
                    recs.append("😞 Negative sentiment - Provide empathetic response")
                
                for rec in recs:
                    st.info(rec)
                
                if not recs:
                    st.success("✅ Standard ticket - Route to appropriate support team")
    
    with tab2:
        if df is not None:
            st.subheader("📊 Analytics Dashboard")
            
            # Apply filters
            filtered_df = df.copy()
            if selected_category != 'All':
                filtered_df = filtered_df[filtered_df['category'] == selected_category]
            if selected_priority != 'All':
                filtered_df = filtered_df[filtered_df['priority'] == selected_priority]
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Tickets", len(filtered_df))
            with col2:
                st.metric("Categories", filtered_df['category'].nunique())
            with col3:
                high_count = len(filtered_df[filtered_df['priority'] == 'high'])
                st.metric("High Priority", high_count)
            with col4:
                if 'sentiment' in filtered_df.columns:
                    neg_count = len(filtered_df[filtered_df['sentiment'] == 'negative'])
                    st.metric("Negative Sentiment", neg_count)
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Category distribution
                cat_counts = filtered_df['category'].value_counts()
                fig_cat = px.pie(
                    values=cat_counts.values,
                    names=cat_counts.index,
                    title="Category Distribution",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig_cat, use_container_width=True)
            
            with col2:
                # Priority distribution
                pri_counts = filtered_df['priority'].value_counts()
                fig_pri = px.bar(
                    x=pri_counts.index,
                    y=pri_counts.values,
                    title="Priority Distribution",
                    color=pri_counts.index,
                    color_discrete_sequence=['#2ECC71', '#F39C12', '#E74C3C']
                )
                st.plotly_chart(fig_pri, use_container_width=True)
            
            # Sentiment distribution
            if 'sentiment' in filtered_df.columns:
                sent_counts = filtered_df['sentiment'].value_counts()
                fig_sent = px.pie(
                    values=sent_counts.values,
                    names=sent_counts.index,
                    title="Sentiment Distribution",
                    color=sent_counts.index,
                    color_discrete_map={'positive': '#4ECDC4', 'neutral': '#95A5A6', 'negative': '#FF6B6B'}
                )
                st.plotly_chart(fig_sent, use_container_width=True)
    
    with tab3:
        if df is not None:
            st.subheader("📁 Ticket Explorer")
            
            # Search
            search_term = st.text_input("🔍 Search tickets:", placeholder="Enter keywords...")
            
            # Filter by search
            if search_term:
                mask = df['description'].str.contains(search_term, case=False, na=False)
                display_df = df[mask].head(100)
            else:
                display_df = df.head(100)
            
            st.write(f"Showing {len(display_df)} tickets")
            
            # Display tickets
            for idx, row in display_df.iterrows():
                with st.expander(f"🎫 Ticket #{row.name} - {row['category']} - {row['priority'].upper()} Priority"):
                    st.write("**Description:**", str(row['description'])[:500])
                    st.write("**Category:**", row['category'])
                    st.write("**Priority:**", row['priority'])
                    if 'sentiment' in row:
                        st.write("**Sentiment:**", row['sentiment'])
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<center>🚀 Powered by Machine Learning | IT Support Ticket Analyzer v1.0</center>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()