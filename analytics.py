# src/analytics.py
import pandas as pd
import numpy as np
from collections import Counter
from typing import Dict, List, Any

class TicketAnalytics:
    """Analytics engine for ticket data"""
    
    def __init__(self, tickets_df: pd.DataFrame):
        self.tickets_df = tickets_df
        self.insights = []
        
    def get_basic_stats(self) -> Dict[str, Any]:
        """Calculate basic statistics"""
        stats = {
            'total_tickets': len(self.tickets_df),
            'unique_categories': self.tickets_df['category'].nunique() if 'category' in self.tickets_df.columns else 0,
            'avg_ticket_length': self.tickets_df['processed_text'].str.len().mean() if 'processed_text' in self.tickets_df.columns else 0,
            'avg_token_count': self.tickets_df['token_count'].mean() if 'token_count' in self.tickets_df.columns else 0,
            'empty_tickets': (self.tickets_df['processed_text'] == '').sum() if 'processed_text' in self.tickets_df.columns else 0
        }
        return stats
    
    def get_category_distribution(self) -> Dict[str, int]:
        """Get distribution of ticket categories"""
        if 'category' in self.tickets_df.columns:
            return self.tickets_df['category'].value_counts().to_dict()
        return {}
    
    def get_priority_distribution(self) -> Dict[str, int]:
        """Get distribution of priorities"""
        if 'priority' in self.tickets_df.columns:
            return self.tickets_df['priority'].value_counts().to_dict()
        return {}
    
    def get_sentiment_distribution(self) -> Dict[str, int]:
        """Get sentiment distribution"""
        if 'sentiment' in self.tickets_df.columns:
            return self.tickets_df['sentiment'].value_counts().to_dict()
        return {}
    
    def get_common_issues(self, top_n: int = 10) -> List[tuple]:
        """Extract most common issues using keywords"""
        if 'processed_text' not in self.tickets_df.columns:
            return []
        
        all_text = ' '.join(self.tickets_df['processed_text'].tolist())
        words = all_text.split()
        word_freq = Counter(words)
        return word_freq.most_common(top_n)
    
    def get_category_metrics(self) -> pd.DataFrame:
        """Get detailed metrics per category"""
        if 'category' not in self.tickets_df.columns:
            return pd.DataFrame()
        
        metrics = []
        for category in self.tickets_df['category'].unique():
            cat_df = self.tickets_df[self.tickets_df['category'] == category]
            
            metric = {
                'category': category,
                'count': len(cat_df),
                'avg_tokens': cat_df['token_count'].mean() if 'token_count' in cat_df.columns else 0,
                'high_priority_pct': (cat_df['priority'] == 'high').mean() * 100 if 'priority' in cat_df.columns else 0,
                'negative_sentiment_pct': (cat_df['sentiment'] == 'negative').mean() * 100 if 'sentiment' in cat_df.columns else 0
            }
            metrics.append(metric)
        
        return pd.DataFrame(metrics)
    
    def get_time_based_trends(self, date_column: str = 'created_date') -> pd.Series:
        """Get ticket trends over time"""
        if date_column in self.tickets_df.columns:
            self.tickets_df[date_column] = pd.to_datetime(self.tickets_df[date_column])
            daily_tickets = self.tickets_df.groupby(
                self.tickets_df[date_column].dt.date
            ).size()
            return daily_tickets
        return pd.Series()
    
    def generate_insights(self) -> List[str]:
        """Generate actionable insights from data"""
        insights = []
        
        # Category insights
        cat_dist = self.get_category_distribution()
        if cat_dist:
            most_common = max(cat_dist, key=cat_dist.get)
            insights.append(f"📌 Most common issue category: **{most_common}** ({cat_dist[most_common]} tickets)")
        
        # Priority insights
        pri_dist = self.get_priority_distribution()
        if pri_dist and 'high' in pri_dist:
            high_pct = (pri_dist['high'] / sum(pri_dist.values())) * 100
            insights.append(f"⚠️ High priority tickets: **{high_pct:.1f}%** of total")
        
        if pri_dist and 'critical' in pri_dist:
            critical_pct = (pri_dist['critical'] / sum(pri_dist.values())) * 100
            insights.append(f"🚨 Critical tickets: **{critical_pct:.1f}%** - Immediate attention needed")
        
        # Sentiment insights
        sent_dist = self.get_sentiment_distribution()
        if sent_dist and 'negative' in sent_dist:
            neg_pct = (sent_dist['negative'] / sum(sent_dist.values())) * 100
            insights.append(f"😞 User sentiment is **{neg_pct:.1f}% negative** - Consider improving support experience")
        
        # Category-specific insights
        cat_metrics = self.get_category_metrics()
        if not cat_metrics.empty:
            worst_category = cat_metrics.loc[cat_metrics['negative_sentiment_pct'].idxmax()]
            insights.append(f"🔴 Highest negative sentiment: **{worst_category['category']}** ({worst_category['negative_sentiment_pct']:.1f}% negative)")
            
            most_urgent = cat_metrics.loc[cat_metrics['high_priority_pct'].idxmax()]
            insights.append(f"⚡ Most urgent category: **{most_urgent['category']}** ({most_urgent['high_priority_pct']:.1f}% high priority)")
        
        return insights