import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from src.data_preprocessing import load_data, preprocess_data, split_data
from src.model_training import train_logistic_regression, train_random_forest, train_svm, train_xgboost, save_model
from src.evaluate_models import evaluate_model
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(
    page_title="AdOptima - Term Deposit Prediction",
    layout="wide",
    page_icon="🏦",
    initial_sidebar_state="expanded"
)

# Modern Custom CSS with Dark Theme
st.markdown("""
    <style>
    /* Global Styles */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Header Styles */
    .header-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        text-align: center;
    }

    .header-title {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(45deg, #fff, #e0e7ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .header-subtitle {
        font-size: 1.2rem;
        opacity: 0.9;
        margin-bottom: 0;
    }

    /* Card Styles */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0,0,0,0.2);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #fff;
        margin-bottom: 0.5rem;
    }

    .metric-label {
        font-size: 0.9rem;
        color: rgba(255,255,255,0.8);
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Info Cards */
    .info-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.1);
    }

    .success-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }

    .warning-card {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }

    /* Button Styles */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        width: 100%;
    }

    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.3);
    }

    /* Sidebar Styles */
    .sidebar-content {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }

    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }

    /* DataFrame Styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    /* Tab Styles */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.1);
        padding: 0.5rem;
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: white;
        padding: 0.5rem 1rem;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Input Fields */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.1);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 8px;
        color: white;
        padding: 0.5rem;
    }

    .stTextInput > div > div > input::placeholder,
    .stNumberInput > div > div > input::placeholder {
        color: rgba(255,255,255,0.6);
    }

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2, #667eea);
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'label_encoders' not in st.session_state:
    st.session_state.label_encoders = None
if 'target_encoder' not in st.session_state:
    st.session_state.target_encoder = None

def load_all_models():
    """Load all pre-trained models."""
    models_dir = 'models'
    models_dict = {}
    
    try:
        if os.path.exists(os.path.join(models_dir, 'logistic_regression.pkl')):
            models_dict['Logistic Regression'] = joblib.load(os.path.join(models_dir, 'logistic_regression.pkl'))
        
        if os.path.exists(os.path.join(models_dir, 'random_forest.pkl')):
            models_dict['Random Forest'] = joblib.load(os.path.join(models_dir, 'random_forest.pkl'))
        
        if os.path.exists(os.path.join(models_dir, 'svm.pkl')):
            models_dict['SVM'] = joblib.load(os.path.join(models_dir, 'svm.pkl'))
        
        if os.path.exists(os.path.join(models_dir, 'xgboost.pkl')):
            models_dict['XGBoost'] = joblib.load(os.path.join(models_dir, 'xgboost.pkl'))
        
        st.session_state.scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        st.session_state.label_encoders = joblib.load(os.path.join(models_dir, 'label_encoders.pkl'))
        st.session_state.target_encoder = joblib.load(os.path.join(models_dir, 'target_encoder.pkl'))
        
        st.session_state.models = models_dict
        return True, models_dict
    except Exception as e:
        return False, str(e)

def train_all_models():
    """Train all models and save them."""
    try:
        if not os.path.exists('data/bank_fixed.csv'):
            st.error("Data file 'data/bank_fixed.csv' not found!")
            return False
        
        with st.spinner("Loading and preprocessing data..."):
            df = load_data('data/bank_fixed.csv')
            df_processed, label_encoders, scaler = preprocess_data(df, is_training=True)
            X_train, X_test, y_train, y_test = split_data(df_processed)
        
        with st.spinner("Training Logistic Regression..."):
            lr_model = train_logistic_regression(X_train, y_train)
            save_model(lr_model, 'logistic_regression.pkl')
        
        with st.spinner("Training Random Forest..."):
            rf_model = train_random_forest(X_train, y_train)
            save_model(rf_model, 'random_forest.pkl')
        
        with st.spinner("Training SVM..."):
            svm_model = train_svm(X_train, y_train)
            save_model(svm_model, 'svm.pkl')
        
        with st.spinner("Training XGBoost..."):
            xgb_model = train_xgboost(X_train, y_train)
            save_model(xgb_model, 'xgboost.pkl')
        
        # Load models back to session
        load_all_models()
        
        # Evaluate and display results
        st.session_state.training_results = {
            'X_test': X_test,
            'y_test': y_test,
            'models': {
                'Logistic Regression': lr_model,
                'Random Forest': rf_model,
                'SVM': svm_model,
                'XGBoost': xgb_model
            }
        }
        
        return True
    except Exception as e:
        st.error(f"Error during training: {str(e)}")
        return False

def prepare_input_for_prediction(input_data):
    """Prepare user input for prediction."""
    try:
        df = pd.DataFrame([input_data])
        df, _, _ = preprocess_data(df, is_training=False, 
                                   scaler=st.session_state.scaler,
                                   label_encoders=st.session_state.label_encoders)
        return df
    except Exception as e:
        st.error(f"Error preparing input: {str(e)}")
        return None

def make_predictions(input_df):
    """Make predictions with all models."""
    if input_df is None or len(st.session_state.models) == 0:
        st.error("Models not loaded. Please train models first.")
        return None
    
    predictions_dict = {}
    probabilities_dict = {}
    
    try:
        for model_name, model in st.session_state.models.items():
            pred = model.predict(input_df)[0]
            predictions_dict[model_name] = "Will Subscribe to Term Deposit" if pred == 1 else "Will Not Subscribe to Term Deposit"
            
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(input_df)[0]
                probabilities_dict[model_name] = {
                    'No': prob[0] * 100,
                    'Yes': prob[1] * 100
                }
            else:
                probabilities_dict[model_name] = None
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None
    
    return predictions_dict, probabilities_dict

# Main App
# Custom Header
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">🏦 AdOptima</h1>
        <p class="header-subtitle">Advanced Term Deposit Prediction System</p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar with modern design
with st.sidebar:
    st.markdown('<div class="sidebar-content">', unsafe_allow_html=True)
    st.header("🧭 Navigation")
    page_options = ["🏠 Home", "🚀 Train Models", "🔮 Make Predictions", "📊 Model Comparison", "ℹ️ About"]
    page_display = st.radio(
        "",
        page_options,
        label_visibility="collapsed"
    )
    # Map display names to page names
    page_map = {
        "🏠 Home": "Home",
        "🚀 Train Models": "Train Models",
        "🔮 Make Predictions": "Make Predictions",
        "📊 Model Comparison": "Model Comparison",
        "ℹ️ About": "About"
    }
    page = page_map.get(page_display, "Home")
    st.markdown('</div>', unsafe_allow_html=True)

# Page: Home
if page == "Home":
    # Hero Section
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">Welcome to the Future of Term Deposit Prediction</h2>
        <p style="color: rgba(255,255,255,0.8); font-size: 1.2rem; line-height: 1.6;">
            Harness the power of advanced machine learning to predict term deposit subscriptions with unprecedented accuracy
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature Cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🤖</div>
            <div class="metric-value">4 Models</div>
            <div class="metric-label">ML Algorithms</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>
            <div class="metric-value">Real-time</div>
            <div class="metric-label">Analytics</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🔮</div>
            <div class="metric-value">Instant</div>
            <div class="metric-label">Predictions</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📈</div>
            <div class="metric-value">High</div>
            <div class="metric-label">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    # Quick Start Guide
    st.markdown("""
    <div class="info-card">
        <h3 style="color: white; margin-bottom: 1rem;">🚀 Quick Start Guide</h3>
        <div style="display: flex; justify-content: space-between; flex-wrap: wrap;">
            <div style="flex: 1; min-width: 200px; margin: 0.5rem;">
                <h4 style="color: white;">1. Train Models</h4>
                <p style="color: rgba(255,255,255,0.8);">Go to Train Models to build your ML models</p>
            </div>
            <div style="flex: 1; min-width: 200px; margin: 0.5rem;">
                <h4 style="color: white;">2. Make Predictions</h4>
                <p style="color: rgba(255,255,255,0.8);">Input customer data for instant predictions</p>
            </div>
            <div style="flex: 1; min-width: 200px; margin: 0.5rem;">
                <h4 style="color: white;">3. Compare Performance</h4>
                <p style="color: rgba(255,255,255,0.8);">Analyze model metrics and visualizations</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Model Status
    models_loaded, error_msg = load_all_models()

    if models_loaded:
        st.markdown(f"""
        <div class="success-card">
            <h3 style="color: white; margin-bottom: 1rem;">✅ Models Status: Ready</h3>
            <p style="color: rgba(255,255,255,0.9); font-size: 1.1rem;">
                All {len(st.session_state.models)} machine learning models are loaded and ready for predictions!
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Model Grid
        st.markdown("<h3 style='color: white; text-align: center; margin: 2rem 0 1rem 0;'>Available Models</h3>", unsafe_allow_html=True)
        cols = st.columns(4)
        model_icons = ["📈", "🌳", "🎯", "⚡"]
        for idx, (model_name, icon) in enumerate(zip(st.session_state.models.keys(), model_icons)):
            with cols[idx]:
                st.markdown(f"""
                <div class="metric-card" style="text-align: center; padding: 1rem;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
                    <div style="color: white; font-weight: 600; font-size: 0.9rem;">{model_name}</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="warning-card">
            <h3 style="color: white; margin-bottom: 1rem;">⚠️ Models Not Trained</h3>
            <p style="color: rgba(255,255,255,0.9);">
                Please go to the "Train Models" page to build your machine learning models first.
            </p>
            <p style="color: rgba(255,255,255,0.7); font-size: 0.9rem;">
                Error: {error_msg}
            </p>
        </div>
        """, unsafe_allow_html=True)

# Page: Train Models
elif page == "Train Models":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">🚀 Model Training Center</h2>
        <p style="color: rgba(255,255,255,0.8); font-size: 1.1rem;">
            Train powerful machine learning models for accurate term deposit predictions
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Model Info Cards
    st.markdown("""
    <div class="info-card">
        <h3 style="color: white; margin-bottom: 1rem;">🤖 Available Models</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1rem;">
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 8px;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">📈 Logistic Regression</div>
                <p style="color: rgba(255,255,255,0.8); margin: 0;">Fast, interpretable linear classifier</p>
            </div>
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 8px;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🌳 Random Forest</div>
                <p style="color: rgba(255,255,255,0.8); margin: 0;">Ensemble method with high accuracy</p>
            </div>
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 8px;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🎯 Support Vector Machine</div>
                <p style="color: rgba(255,255,255,0.8); margin: 0;">Powerful classifier for complex patterns</p>
            </div>
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 8px;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">⚡ XGBoost</div>
                <p style="color: rgba(255,255,255,0.8); margin: 0;">Advanced gradient boosting algorithm</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Training Button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀 Start Training All Models", key="train_btn", use_container_width=True):
        if train_all_models():
            st.markdown("""
            <div class="success-card">
                <h3 style="color: white; margin-bottom: 1rem;">✅ Training Complete!</h3>
                <p style="color: rgba(255,255,255,0.9); font-size: 1.1rem;">
                    All models have been successfully trained and saved!
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Display training results with modern cards
            if 'training_results' in st.session_state:
                st.markdown("<h3 style='color: white; text-align: center; margin: 2rem 0 1rem 0;'>📊 Model Performance Results</h3>", unsafe_allow_html=True)

                cols = st.columns(4)
                model_icons = ["📈", "🌳", "🎯", "⚡"]

                for idx, (model_name, model) in enumerate(st.session_state.training_results['models'].items()):
                    metrics = evaluate_model(model,
                                           st.session_state.training_results['X_test'],
                                           st.session_state.training_results['y_test'])

                    with cols[idx]:
                        st.markdown(f"""
                        <div class="metric-card" style="text-align: center;">
                            <div style="font-size: 2rem; margin-bottom: 0.5rem;">{model_icons[idx]}</div>
                            <h4 style="color: white; margin: 0.5rem 0;">{model_name}</h4>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; margin-top: 1rem;">
                                <div>
                                    <div class="metric-value" style="font-size: 1.2rem;">{metrics['Accuracy']:.3f}</div>
                                    <div class="metric-label">Accuracy</div>
                                </div>
                                <div>
                                    <div class="metric-value" style="font-size: 1.2rem;">{metrics['Precision']:.3f}</div>
                                    <div class="metric-label">Precision</div>
                                </div>
                                <div>
                                    <div class="metric-value" style="font-size: 1.2rem;">{metrics['Recall']:.3f}</div>
                                    <div class="metric-label">Recall</div>
                                </div>
                                <div>
                                    <div class="metric-value" style="font-size: 1.2rem;">{metrics['F1 Score']:.3f}</div>
                                    <div class="metric-label">F1 Score</div>
                                </div>
                            </div>
                            <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.2);">
                                <div class="metric-value" style="font-size: 1rem;">{metrics['ROC AUC']:.3f}</div>
                                <div class="metric-label">ROC AUC</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

# Page: Make Predictions
elif page == "Make Predictions":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">🔮 AI Prediction Engine</h2>
        <p style="color: rgba(255,255,255,0.8); font-size: 1.1rem;">
            Enter customer details to get instant term deposit subscription predictions from all models
        </p>
    </div>
    """, unsafe_allow_html=True)

    models_loaded, _ = load_all_models()

    if not models_loaded:
        st.markdown("""
        <div class="warning-card">
            <h3 style="color: white; margin-bottom: 1rem;">⚠️ Models Not Available</h3>
            <p style="color: rgba(255,255,255,0.9);">
                Please train your models first in the "Train Models" section before making predictions.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="info-card">
            <h3 style="color: white; margin-bottom: 1rem;">📝 Customer Information Form</h3>
            <p style="color: rgba(255,255,255,0.8);">
                Fill in the customer details below to generate predictions from all 4 machine learning models
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Input Form with modern styling
        col1, col2, col3 = st.columns(3)

        # Demographics
        with col1:
            st.markdown("""
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                <h4 style="color: white; margin-bottom: 1rem;">👤 Demographics</h4>
            </div>
            """, unsafe_allow_html=True)
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            job = st.selectbox("Job", ["admin.", "technician", "services", "management", "retired",
                                       "blue-collar", "unemployed", "entrepreneur", "housemaid", "unknown",
                                       "self-employed", "student"])
            marital = st.selectbox("Marital Status", ["married", "single", "divorced"])
            education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])

        # Contact Information
        with col2:
            st.markdown("""
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                <h4 style="color: white; margin-bottom: 1rem;">📞 Contact Info</h4>
            </div>
            """, unsafe_allow_html=True)
            default = st.selectbox("Has Credit in Default", ["yes", "no"])
            housing = st.selectbox("Has Housing Loan", ["yes", "no"])
            loan = st.selectbox("Has Personal Loan", ["yes", "no"])
            contact = st.selectbox("Contact Type", ["cellular", "telephone"])

        # Banking Activity
        with col3:
            st.markdown("""
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                <h4 style="color: white; margin-bottom: 1rem;">🏦 Banking Activity</h4>
            </div>
            """, unsafe_allow_html=True)
            balance = st.number_input("Account Balance (€)", value=0, step=100)
            day = st.number_input("Day of Month", min_value=1, max_value=31, value=15)
            month = st.selectbox("Month", ["jan", "feb", "mar", "apr", "may", "jun",
                                          "jul", "aug", "sep", "oct", "nov", "dec"])
            duration = st.number_input("Last Contact Duration (seconds)", value=180)
            campaign = st.number_input("Campaign Contacts", min_value=1, value=1)
            pdays = st.number_input("Days Since Last Contact", min_value=-1, value=-1)
            previous = st.number_input("Previous Campaign Contacts", min_value=0, value=0)
            poutcome = st.selectbox("Previous Campaign Outcome", ["unknown", "failure", "success"])

        # Prediction Button
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Generate AI Predictions", use_container_width=True):
            input_data = {
                'age': age,
                'job': job,
                'marital': marital,
                'education': education,
                'default': default,
                'balance': balance,
                'housing': housing,
                'loan': loan,
                'contact': contact,
                'day': day,
                'month': month,
                'duration': duration,
                'campaign': campaign,
                'pdays': pdays,
                'previous': previous,
                'poutcome': poutcome
            }

            # Display chosen options
            st.markdown("""
            <div style="background: rgba(255,255,255,0.1); padding: 1.5rem; border-radius: 15px; margin-bottom: 2rem;">
                <h3 style="color: white; margin-bottom: 1rem;">📋 Chosen Options Summary</h3>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Demographics:**")
                st.write(f"Age: {input_data['age']}")
                st.write(f"Job: {input_data['job']}")
                st.write(f"Marital: {input_data['marital']}")
                st.write(f"Education: {input_data['education']}")

            with col2:
                st.markdown("**Contact & Loans:**")
                st.write(f"Credit Default: {input_data['default']}")
                st.write(f"Housing Loan: {input_data['housing']}")
                st.write(f"Personal Loan: {input_data['loan']}")
                st.write(f"Contact Type: {input_data['contact']}")

            with col3:
                st.markdown("**Banking Activity:**")
                st.write(f"Balance: €{input_data['balance']}")
                st.write(f"Last Contact: {input_data['month']} {input_data['day']}")
                st.write(f"Duration: {input_data['duration']}s")
                st.write(f"Campaign Contacts: {input_data['campaign']}")
                st.write(f"Days Since Last: {input_data['pdays']}")
                st.write(f"Previous Contacts: {input_data['previous']}")
                st.write(f"Previous Outcome: {input_data['poutcome']}")

            input_df = prepare_input_for_prediction(input_data)

            if input_df is not None:
                predictions, probabilities = make_predictions(input_df)

                if predictions is not None:
                    st.markdown("""
                    <div style="text-align: center; margin: 2rem 0;">
                        <h2 style="color: white; font-size: 2rem;">🎯 Prediction Results</h2>
                        <p style="color: rgba(255,255,255,0.8);">AI-powered term deposit subscription predictions from all models</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Display predictions in modern cards
                    cols = st.columns(len(predictions))
                    model_icons = ["📈", "🌳", "🎯", "⚡"]

                    for idx, (model_name, prediction) in enumerate(predictions.items()):
                        with cols[idx]:
                            # Determine card color based on prediction
                            card_bg = "linear-gradient(135deg, #4CAF50 0%, #45a049 100%)" if "Will Get" in prediction else "linear-gradient(135deg, #f44336 0%, #d32f2f 100%)"
                            status_icon = "✅" if "Will Get" in prediction else "❌"

                            st.markdown(f"""
                            <div class="metric-card" style="background: {card_bg}; text-align: center; border: 2px solid rgba(255,255,255,0.3);">
                                <div style="font-size: 2rem; margin-bottom: 0.5rem;">{model_icons[idx]}</div>
                                <h4 style="color: white; margin: 0.5rem 0; font-weight: 600;">{model_name}</h4>
                                <div style="font-size: 1.2rem; font-weight: 700; margin: 1rem 0;">{status_icon} {prediction}</div>
                            """, unsafe_allow_html=True)

                            if probabilities[model_name]:
                                prob_value = float(probabilities[model_name]['Yes'] / 100)
                                prob_percentage = probabilities[model_name]['Yes']

                                # Progress bar styling
                                st.markdown(f"""
                                <div style="margin-top: 1rem;">
                                    <div style="color: rgba(255,255,255,0.9); font-size: 0.9rem; margin-bottom: 0.5rem;">
                                        Term Deposit Subscription Probability: {prob_percentage:.1f}%
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                                st.progress(prob_value, text="")

                            st.markdown("</div>", unsafe_allow_html=True)

# Page: Model Comparison
elif page == "Model Comparison":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">📊 AI Model Analytics</h2>
        <p style="color: rgba(255,255,255,0.8); font-size: 1.1rem;">
            Comprehensive performance analysis and comparison of all machine learning models
        </p>
    </div>
    """, unsafe_allow_html=True)

    models_loaded, _ = load_all_models()

    if not models_loaded or 'training_results' not in st.session_state:
        st.markdown("""
        <div class="warning-card">
            <h3 style="color: white; margin-bottom: 1rem;">⚠️ No Training Data Available</h3>
            <p style="color: rgba(255,255,255,0.9);">
                Please train your models first in the "Train Models" section to view performance comparisons and analytics.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Evaluate all models
        metrics_dict = {}
        for model_name, model in st.session_state.training_results['models'].items():
            metrics = evaluate_model(model,
                                    st.session_state.training_results['X_test'],
                                    st.session_state.training_results['y_test'])
            metrics_dict[model_name] = metrics

        # Create comparison dataframe with modern styling
        df_comparison = pd.DataFrame(metrics_dict).T

        st.markdown("""
        <div class="info-card">
            <h3 style="color: white; margin-bottom: 1rem;">📈 Performance Metrics Overview</h3>
            <p style="color: rgba(255,255,255,0.8);">
                Detailed comparison of accuracy, precision, recall, F1-score, and ROC AUC across all models
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Style the dataframe
        styled_df = df_comparison.style.format("{:.4f}").background_gradient(cmap='Blues', axis=0)
        st.dataframe(styled_df, use_container_width=True)

        # Modern Visualizations
        st.markdown("<h3 style='color: white; text-align: center; margin: 3rem 0 2rem 0;'>📊 Performance Visualizations</h3>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="metric-card" style="padding: 1rem;">
                <h4 style="color: white; text-align: center; margin-bottom: 1rem;">🎯 Accuracy Comparison</h4>
            </div>
            """, unsafe_allow_html=True)
            fig = px.bar(df_comparison, y='Accuracy', title='',
                        color=df_comparison.index,
                        color_discrete_sequence=['#667eea', '#764ba2', '#f093fb', '#f5576c'])
            fig.update_layout(showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            fig.update_traces(marker=dict(line=dict(width=2, color='rgba(255,255,255,0.3)')))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("""
            <div class="metric-card" style="padding: 1rem;">
                <h4 style="color: white; text-align: center; margin-bottom: 1rem;">⚖️ F1 Score Comparison</h4>
            </div>
            """, unsafe_allow_html=True)
            fig = px.bar(df_comparison, y='F1 Score', title='',
                        color=df_comparison.index,
                        color_discrete_sequence=['#667eea', '#764ba2', '#f093fb', '#f5576c'])
            fig.update_layout(showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            fig.update_traces(marker=dict(line=dict(width=2, color='rgba(255,255,255,0.3)')))
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)

        with col3:
            st.markdown("""
            <div class="metric-card" style="padding: 1rem;">
                <h4 style="color: white; text-align: center; margin-bottom: 1rem;">📍 Precision vs Recall Trade-off</h4>
            </div>
            """, unsafe_allow_html=True)
            fig = go.Figure(data=[
                go.Scatter(x=df_comparison['Precision'], y=df_comparison['Recall'],
                          mode='markers+text', text=df_comparison.index, textposition='top center',
                          marker=dict(size=15, color=['#667eea', '#764ba2', '#f093fb', '#f5576c'],
                                    line=dict(width=2, color='white')))
            ])
            fig.update_layout(xaxis_title='Precision', yaxis_title='Recall',
                            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='white'))
            fig.update_xaxes(gridcolor='rgba(255,255,255,0.1)', linecolor='rgba(255,255,255,0.3)')
            fig.update_yaxes(gridcolor='rgba(255,255,255,0.1)', linecolor='rgba(255,255,255,0.3)')
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            st.markdown("""
            <div class="metric-card" style="padding: 1rem;">
                <h4 style="color: white; text-align: center; margin-bottom: 1rem;">🚀 ROC AUC Performance</h4>
            </div>
            """, unsafe_allow_html=True)
            fig = px.bar(df_comparison, y='ROC AUC', title='',
                        color=df_comparison.index,
                        color_discrete_sequence=['#667eea', '#764ba2', '#f093fb', '#f5576c'])
            fig.update_layout(showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            fig.update_traces(marker=dict(line=dict(width=2, color='rgba(255,255,255,0.3)')))
            st.plotly_chart(fig, use_container_width=True)

# Page: About
elif page == "About":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">ℹ️ About AdOptima</h2>
        <p style="color: rgba(255,255,255,0.8); font-size: 1.1rem;">
            Discover the technology and vision behind our AI-powered term deposit prediction system
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Project Overview Card
    st.markdown("""
    <div class="info-card">
        <h3 style="color: white; margin-bottom: 1rem;">🎯 Project Overview</h3>
        <p style="color: rgba(255,255,255,0.9); font-size: 1.1rem; line-height: 1.6;">
            AdOptima is a cutting-edge machine learning application that leverages advanced AI algorithms
            to predict customer term deposit subscription outcomes with unprecedented accuracy. Our system analyzes
            comprehensive customer profiles to provide data-driven insights for financial decision making.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Models Section
    st.markdown("<h3 style='color: white; text-align: center; margin: 3rem 0 2rem 0;'>🤖 AI Models</h3>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    models_info = [
        {"name": "Logistic Regression", "icon": "📈", "desc": "Fast, interpretable linear classifier with probabilistic outputs", "color": "#667eea"},
        {"name": "Random Forest", "icon": "🌳", "desc": "Ensemble method combining multiple decision trees", "color": "#764ba2"},
        {"name": "Support Vector Machine", "icon": "🎯", "desc": "Powerful classifier optimized for speed and accuracy", "color": "#f093fb"},
        {"name": "XGBoost", "icon": "⚡", "desc": "Advanced gradient boosting with exceptional performance", "color": "#f5576c"}
    ]

    for idx, model in enumerate(models_info):
        with [col1, col2, col3, col4][idx]:
            st.markdown(f"""
            <div class="metric-card" style="text-align: center; min-height: 200px;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">{model['icon']}</div>
                <h4 style="color: white; margin: 0.5rem 0;">{model['name']}</h4>
                <p style="color: rgba(255,255,255,0.8); font-size: 0.9rem; line-height: 1.4;">
                    {model['desc']}
                </p>
            </div>
            """, unsafe_allow_html=True)

    # Dataset & Features
    st.markdown("<h3 style='color: white; text-align: center; margin: 3rem 0 2rem 0;'>📊 Dataset & Features</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: white; margin-bottom: 1rem;">📋 Dataset Information</h4>
            <ul style="color: rgba(255,255,255,0.9); line-height: 1.8;">
                <li><strong>Bank Marketing Dataset</strong> - Real-world financial data</li>
                <li><strong>45,211 customer records</strong> for comprehensive analysis</li>
                <li><strong>16 predictive features</strong> capturing customer behavior</li>
                <li><strong>Binary classification</strong> - Term deposit subscription prediction</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: white; margin-bottom: 1rem;">🎨 Feature Categories</h4>
            <ul style="color: rgba(255,255,255,0.9); line-height: 1.8;">
                <li><strong>👤 Demographics:</strong> Age, job, marital status, education</li>
                <li><strong>🏦 Banking:</strong> Balance, loans, credit defaults</li>
                <li><strong>📞 Contact:</strong> Communication preferences and history</li>
                <li><strong>📈 Campaign:</strong> Marketing interaction data</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Technologies
    st.markdown("<h3 style='color: white; text-align: center; margin: 3rem 0 2rem 0;'>🛠️ Technology Stack</h3>", unsafe_allow_html=True)

    tech_stack = [
        {"name": "Python", "icon": "🐍", "desc": "Core programming language"},
        {"name": "Streamlit", "icon": "🌊", "desc": "Modern web application framework"},
        {"name": "Scikit-learn", "icon": "🔬", "desc": "Machine learning algorithms"},
        {"name": "XGBoost", "icon": "⚡", "desc": "Advanced gradient boosting"},
        {"name": "Plotly", "icon": "📊", "desc": "Interactive data visualizations"},
        {"name": "Pandas", "icon": "🐼", "desc": "Data manipulation and analysis"}
    ]

    cols = st.columns(3)
    for idx, tech in enumerate(tech_stack):
        with cols[idx % 3]:
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin: 0.5rem 0; text-align: center;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">{tech['icon']}</div>
                <div style="color: white; font-weight: 600;">{tech['name']}</div>
                <div style="color: rgba(255,255,255,0.7); font-size: 0.9rem;">{tech['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

    # Contact Section
    st.markdown("""
    <div class="success-card" style="margin-top: 3rem;">
        <h3 style="color: white; margin-bottom: 1rem; text-align: center;">📧 Get In Touch</h3>
        <p style="color: rgba(255,255,255,0.9); text-align: center; font-size: 1.1rem;">
            Have questions about AdOptima or need technical support?<br>
            Our development team is here to help you harness the power of AI for better financial decisions.
        </p>
        <div style="text-align: center; margin-top: 1.5rem;">
            <div style="color: rgba(255,255,255,0.8); font-size: 0.9rem;">
                🚀 Built with ❤️ for the future of financial technology
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
