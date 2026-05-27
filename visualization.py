# src/visualization.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt

class AdvancedVisualizations:
    """Visualization utilities for dashboard"""
    
    def create_donut_chart(self, data: dict, title: str, colors=None):
        """Create a donut chart"""
        fig = go.Figure(data=[go.Pie(
            labels=list(data.keys()),
            values=list(data.values()),
            hole=0.4,
            marker_colors=colors
        )])
        fig.update_layout(title=title, height=400)
        return fig
    
    def create_bar_chart(self, data: dict, title: str, xlabel: str = "", ylabel: str = ""):
        """Create a bar chart"""
        fig = px.bar(
            x=list(data.keys()),
            y=list(data.values()),
            title=title,
            labels={'x': xlabel, 'y': ylabel}
        )
        return fig
    
    def create_line_chart(self, data: pd.Series, title: str):
        """Create a line chart for trends"""
        fig = px.line(
            x=data.index,
            y=data.values,
            title=title,
            labels={'x': 'Date', 'y': 'Number of Tickets'}
        )
        return fig
    
    def create_wordcloud(self, text_data: str, title: str = "Common Keywords"):
        """Create a word cloud"""
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(text_data)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16)
        return fig
    
    def create_gauge(self, value: float, title: str, max_value: float = 100):
        """Create a gauge chart"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            title={'text': title},
            gauge={'axis': {'range': [0, max_value]},
                   'bar': {'color': "#1E88E5"},
                   'steps': [
                       {'range': [0, max_value/3], 'color': "lightgray"},
                       {'range': [max_value/3, 2*max_value/3], 'color': "gray"}
                   ]}
        ))
        fig.update_layout(height=300)
        return fig