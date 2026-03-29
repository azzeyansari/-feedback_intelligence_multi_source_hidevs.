import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

# Import our modules
from src.fetchers import FeedbackFetcher
from src.analyzer import FeedbackAnalyzer
from src.vector_db import VectorStoreManager
from src.ai_engine import AIEngine
from src.reporter import ReportGenerator
from src.utils.logger import get_logger

load_dotenv()
logger = get_logger("streamlit_app")

# Page Config
st.set_page_config(
    page_title="Feedback Intelligence Hub",
    page_icon="[V]",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium SaaS Custom CSS (Midnight Aurora Glassmorphism)
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
    /* Global Typography - Precision Targeted */
    .main h1, .main h2, .main h3, .main h4, .main h5, .main h6, 
    .main p, .main li, .main label, .stMetric div, .stMarkdown p, .stAlert p {
        font-family: 'Outfit', sans-serif !important;
    }
    
    .main { 
        background: linear-gradient(135deg, #020617 0%, #0f172a 50%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Strict Icon Protection */
    [data-testid="stIcon"], .stIcon, i, svg, [class*="icon"] {
        font-family: inherit !important;
        font-feature-settings: normal !important;
        font-variant: normal !important;
        text-transform: none !important;
        line-height: 1 !important;
        -webkit-font-smoothing: antialiased !important;
    }
    
    /* Sidebar Styling - Aurora Translucency */
    section[data-testid="stSidebar"] {
        background: rgba(2, 6, 23, 0.8) !important;
        backdrop-filter: blur(25px);
        border-right: 1px solid rgba(34, 211, 238, 0.1);
    }
    
    /* Card/Metric Styling (High-End Glassmorphism) */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.4) !important;
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 24px !important;
        border-radius: 20px !important;
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
        transition: transform 0.3s ease, border-color 0.4s ease, box-shadow 0.4s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-8px);
        border-color: rgba(34, 211, 238, 0.5);
        box-shadow: 0 15px 50px 0 rgba(34, 211, 238, 0.15);
    }
    
    /* Container Styling */
    .stExpander, .stInfo, .stSuccess, .stError {
        background: rgba(30, 41, 59, 0.25) !important;
        backdrop-filter: blur(5px);
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
    }
    
    /* Premium Header Gradient Text */
    .premium-header {
        background: linear-gradient(to right, #22d3ee, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        letter-spacing: -1.5px;
    }
    
    /* Button Overhaul (Vibrant Neon Gradient) */
    .stButton>button {
        background: linear-gradient(90deg, #22d3ee 0%, #6366f1 100%) !important;
        color: white !important;
        font-size: 1rem !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 1.5rem !important;
        box-shadow: 0 4px 20px rgba(34, 211, 238, 0.2) !important;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stButton>button:hover {
        opacity: 1 !important;
        box-shadow: 0 8px 30px rgba(34, 211, 238, 0.4) !important;
        transform: scale(1.03) translateY(-2px);
        filter: brightness(1.1);
    }
    
    /* Input Field Styling */
    .stTextInput>div>div>input {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        color: #f8fafc !important;
        transition: border-color 0.3s ease;
    }
    .stTextInput>div>div>input:focus {
        border-color: #22d3ee !important;
        box-shadow: 0 0 0 1px #22d3ee !important;
    }
    
    /* Tabs & Divider Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: transparent !important;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.3) !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 8px 20px !important;
        color: #94a3b8 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(34, 211, 238, 0.15) !important;
        color: #22d3ee !important;
        border-bottom: 2px solid #22d3ee !important;
    }
    
    hr { border-top: 1px solid rgba(255, 255, 255, 0.08) !important; }
    
    .header-container {
        padding: 3rem 0;
        margin-bottom: 2.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Header & Controls
st.sidebar.markdown("""
<div style="padding: 1rem 0; text-align: center;">
    <h2 style="color: #38bdf8; margin-bottom: 0;">Control Center</h2>
    <p style="color: #94a3b8; font-size: 0.8rem;">Configure Data Ingestion</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    if not os.getenv("GROQ_API_KEY"):
        groq_key = st.text_input("Groq API Key", type="password")
    else:
        groq_key = os.getenv("GROQ_API_KEY")
        st.success("✅ Groq AI Engine Active")
    
    st.markdown("### Analysis Target")
    app_name = st.text_input("Project / App Name", value="", placeholder="e.g. My Password Manager")
    
    st.markdown("### Live Connect (Optional)")
    google_play_id = st.text_input("Google Play ID", value="", placeholder="com.example.app")
    app_store_id = st.text_input("App Store ID", value="", placeholder="123456789")
    
    st.markdown("### Dataset Upload")
    csv_file = st.sidebar.file_uploader("Upload Feedback (CSV)", type=["csv"])
    
    # --- Quick Start / Sample Data Downloader ---
    st.sidebar.divider()
    st.sidebar.markdown("### Resources")
    try:
        sample_path = "data/feedback_data.csv"
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                st.sidebar.download_button(
                    label="Download Sample Dataset",
                    data=f,
                    file_name="sample_feedback_intelligence.csv",
                    mime="text/csv"
                )
    except Exception as e:
        st.sidebar.error(f"Sample data not found: {e}")
        
    st.sidebar.divider()
    if st.sidebar.button("Clear All Data"):
        st.session_state.processed = False
        st.session_state.df = pd.DataFrame()
        st.rerun()
        
    fetch_btn = st.sidebar.button("Run Intelligence Engine")

# Initialize State
if 'df' not in st.session_state:
    st.session_state.df = pd.DataFrame()
if 'processed' not in st.session_state:
    st.session_state.processed = False
if 'vector_manager' not in st.session_state:
    st.session_state.vector_manager = VectorStoreManager()
if 'ai_engine' not in st.session_state:
    st.session_state.ai_engine = AIEngine(api_key=groq_key)
# Main Dashboard Header
st.markdown("""
<div class="header-container">
    <h1 class="premium-header">Feedback Intelligence Dashboard</h1>
    <p style="color: #94a3b8; font-size: 1.1rem; font-weight: 300;">
        Powered by Multi-Source Ingestion & generative AI Insights
    </p>
</div>
""", unsafe_allow_html=True)

if fetch_btn:
    with st.spinner("Aggregating feedback across sources..."):
        fetcher = FeedbackFetcher()
        analyzer = FeedbackAnalyzer()
        
        # Aggregate
        csv_path = "temp_upload.csv" if csv_file else None
        if csv_file:
            with open(csv_path, "wb") as f:
                f.write(csv_file.getbuffer())
        
        df = fetcher.aggregate(play_id=google_play_id, app_id=app_store_id, csv_path=csv_path)
        
        if not df.empty:
            df = analyzer.analyze_sentiment(df)
            st.session_state.df = df
            st.session_state.processed = True
            
            # Reset Vector Store for new dataset to avoid mixing data
            st.session_state.vector_manager = VectorStoreManager()
            st.session_state.vector_manager.add_feedback(df)
            
            # Refresh AI Engine
            st.session_state.ai_engine = AIEngine(api_key=groq_key)
            
            # Show summary
            counts = df['source'].value_counts()
            summary_msg = " | ".join([f"{k}: {v}" for k, v in counts.items()])
            st.success(f"Successfully processed total {len(df)} feedbacks ({summary_msg})")
            
            # Save mapping and metadata for diagnostics
            st.session_state.last_mapping = fetcher.last_mapping
            st.session_state.last_metadata = fetcher.last_metadata
        else:
            st.session_state.processed = False
            st.error("No data found for the provided IDs.")

if st.session_state.processed and not st.session_state.df.empty:
    df = st.session_state.df
    
# --- FILTERS ---
st.sidebar.markdown("### Global Filters")
if st.session_state.processed and not st.session_state.df.empty:
    df_raw = st.session_state.df
    
    # Date Filter
    min_date = df_raw['timestamp'].min().date()
    max_date = df_raw['timestamp'].max().date()
    
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Source Filter
    available_sources = df_raw['source'].unique().tolist()
    sources = st.sidebar.multiselect("Sources", available_sources, default=available_sources)
    
    # Sentiment Filter
    sentiments = st.sidebar.multiselect("Sentiment", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])

    # Apply Filters
    mask = (df_raw['source'].isin(sources)) & \
           (df_raw['sentiment'].isin(sentiments))
    
    if len(date_range) == 2:
        mask = mask & (df_raw['timestamp'].dt.date >= date_range[0]) & (df_raw['timestamp'].dt.date <= date_range[1])
    
    df = df_raw.loc[mask].copy()
else:
    df = pd.DataFrame()

# Main Dashboard Container
analyzer = FeedbackAnalyzer()

if st.session_state.processed and not df.empty:
    # Display Smart App Name if available
    app_display_name = app_name if app_name else st.session_state.last_metadata.get('app_name', 'Unnamed Project')
    st.markdown(f"<h1 class='premium-header' style='font-size: 2.5rem; margin-bottom: 0.5rem;'>{app_display_name}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='opacity: 0.7; margin-bottom: 2rem;'>AI-Driven Sentiment Analysis Dashboard</p>", unsafe_allow_html=True)

    # --- DASHBOARD LAYOUT ---
    tab1, tab2, tab3 = st.tabs(["Business Intelligence", "Competitive Hub", "AI Foresight"])
    
    with tab1:
        # Existing Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Reviews", len(df))
        m2.metric("Avg Rating", round(df['rating'].mean(), 2))
        sent_pct = round((df['compound'].mean() + 1) * 50, 1)
        m3.metric("Brand Sentiment", f"{sent_pct}%")
        m4.metric("Confidence Index", f"{round(df['sentiment_confidence'].mean()*100, 1)}%")
        
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Sentiment Distribution")
            fig = px.pie(df, names='sentiment', color='sentiment', hole=0.4,
                        color_discrete_map={'Positive':'#00cc96', 'Neutral':'#636efa', 'Negative':'#ef553b'})
            fig.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("Topic Saturation")
            topics = analyzer.extract_topics(df)
            for t in topics: st.caption(t)
            
        st.divider()
        st.subheader("Anomaly Detection (Critical Incursions)")
        anomalies = analyzer.detect_anomalies(df)
        if not anomalies.empty:
            for _, row in anomalies.iterrows():
                st.error(f"Sentiment Anomaly detected on {row['timestamp'].date()} | Z-Score: {round(row['sentiment_z'], 2)}")
        else:
            st.success("No significant sentiment anomalies detected in current period.")

    with tab2:
        st.subheader("Direct Competitor Comparison")
        comp_id = st.text_input("Enter Competitor Play ID", placeholder="com.competitor.app")
        if comp_id:
            with st.spinner("Analyzing competitor metrics..."):
                fetcher = FeedbackFetcher()
                comp_df = fetcher.fetch_google_play(comp_id)
                if comp_df:
                    comp_df = pd.DataFrame(comp_df)
                    comp_df = analyzer.analyze_sentiment(comp_df)
                    
                    # Comparison Plot
                    compare_data = pd.DataFrame({
                        'Metric': ['Avg Rating', 'Sentiment Score'],
                        'Your App': [df['rating'].mean(), (df['compound'].mean()+1)*2.5],
                        'Competitor': [comp_df['rating'].mean(), (comp_df['compound'].mean()+1)*2.5]
                    })
                    fig_comp = px.bar(compare_data, x='Metric', y=['Your App', 'Competitor'], barmode='group',
                                     color_discrete_sequence=['#38bdf8', '#818cf8'])
                    st.plotly_chart(fig_comp, use_container_width=True)
                    
                    st.info(f"Summary: Your app is rating {round(df['rating'].mean() - comp_df['rating'].mean(), 2)} points relative to competitor.")

    with tab3:
        st.subheader("Actionable AI Roadmap")
        if st.button("Generate Strategy & Roadmap"):
            with st.spinner("AI is thinking..."):
                context = " ".join(df.sort_values('rating')['content'].head(30).tolist())
                st.session_state.roadmap_text = st.session_state.ai_engine.generate_roadmap(context)
                st.session_state.swot_text = st.session_state.ai_engine.generate_swot(context)
        
        if 'swot_text' in st.session_state:
            col_swot, col_road = st.columns(2)
            with col_swot:
                st.markdown("### SWOT Analysis")
                st.markdown(st.session_state.swot_text)
            with col_road:
                st.markdown("### Strategic Roadmap")
                st.markdown(st.session_state.roadmap_text)

    # --- RAW DATA & REPORTING ---
    st.divider()
    with st.expander("Issue Prioritization (Enterprise View)"):
        prioritized = analyzer.prioritize_issues(df)
        st.dataframe(prioritized, use_container_width=True)

    if st.button("Finalize Ultimate PDF Report"):
        with st.spinner("Compiling Enterprise Report..."):
            try:
                import matplotlib.pyplot as plt
                chart_path = "ultimate_sentiment.png"
                sentiment_counts = df['sentiment'].value_counts()
                plt.figure(figsize=(10, 6))
                plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', 
                        colors=['#00cc96', '#636efa', '#ef553b'])
                plt.title(f"Sentiment Analysis: {app_display_name}")
                plt.savefig(chart_path, bbox_inches='tight', dpi=150)
                plt.close()

                reporter = ReportGenerator()
                metrics = {
                    "Total Reviews": len(df),
                    "Avg Rating": f"{round(df['rating'].mean(), 2)}/5",
                    "Net Sentiment": f"{round((df['compound'].mean() + 1) * 50, 1)}%",
                    "Confidence Index": f"{round(df['sentiment_confidence'].mean() * 100, 1)}%"
                }
                
                pdf_path = reporter.generate_weekly_report(
                    app_display_name, 
                    metrics, 
                    analyzer.extract_topics(df), 
                    analyzer.prioritize_issues(df),
                    swot=st.session_state.get('swot_text'),
                    roadmap=st.session_state.get('roadmap_text'),
                    chart_path=chart_path
                )
                
                if pdf_path and os.path.exists(pdf_path):
                    with open(pdf_path, "rb") as f:
                        st.download_button("Download Ultimate Executive Report", f, file_name=f"Executive_Report_{app_display_name}.pdf")
                    if os.path.exists(chart_path): os.remove(chart_path)
                else:
                    st.error("Report generation failed.")
            except Exception as e:
                st.error(f"Error: {e}")

elif st.session_state.processed:
    st.warning("Filters returned empty set.")
else:
    st.info("Input App IDs to begin.")
