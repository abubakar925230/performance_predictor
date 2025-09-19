import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .prediction-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        margin: 1rem 0;
    }
    
    .success-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    
    .info-box {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Load models and data
# Replace your entire load_models_and_data function with this:

@st.cache_data
def load_models_and_data():
    try:
        # Load models
        rf_model = joblib.load('best_random_forest_model.pkl')
        lr_model = joblib.load('linear_regression_model.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        metadata = joblib.load('model_metadata.pkl')
        
        # Load data with correct separator and quote handling
        data = pd.read_csv('data.csv', sep=';', quotechar='"')
        
        # Convert numeric columns that might be strings
        numeric_columns = ['G1', 'G2', 'G3', 'age', 'Medu', 'Fedu', 'traveltime', 
                          'studytime', 'failures', 'famrel', 'freetime', 'goout', 
                          'Dalc', 'Walc', 'health', 'absences']
        
        for col in numeric_columns:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col].astype(str).str.strip('"'), errors='coerce')
        
        return rf_model, lr_model, label_encoders, metadata, data
    except FileNotFoundError as e:
        st.error(f"Model files not found. Please run the main analysis script first. Error: {e}")
        return None, None, None, None, None
    except FileNotFoundError as e:
        st.error(f"Model files not found. Please run the main analysis script first. Error: {e}")
        return None, None, None, None, None

# Load everything
rf_model, lr_model, label_encoders, metadata, original_data = load_models_and_data()

if rf_model is None:
    st.stop()

# Title
st.markdown('<h1 class="main-header">🎓 Student Performance Prediction System</h1>', 
            unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("🚀 Navigation")
page = st.sidebar.selectbox(
    "Choose Dashboard",
    ["🏠 Home", "🎯 Prediction Dashboard", "📊 Model Evaluation", "🔧 Developer Tools", "📚 About the Models"]
)

# HOME PAGE
if page == "🏠 Home":
    st.markdown("""
    <div class="info-box">
        <h2>Welcome to the Student Performance Prediction System!</h2>
        <p>This advanced machine learning system predicts student final grades (G3) based on various academic and socio-economic factors.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-container">
            <h3>🎯 Prediction</h3>
            <p>Get instant grade predictions for any student profile</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-container">
            <h3>📊 Evaluation</h3>
            <p>Comprehensive model performance analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-container">
            <h3>🔧 Developer Tools</h3>
            <p>Feature importance and model explainability</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Dataset overview
    st.markdown("## 📈 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Students", len(original_data))
    with col2:
        st.metric("📋 Features", len(metadata['feature_names']))
    with col3:
        st.metric("📈 Avg Final Grade", f"{original_data['G3'].mean():.2f}")
    with col4:
        st.metric("🎯 Grade Range", f"{original_data['G3'].min()}-{original_data['G3'].max()}")
    
    # Quick visualization
    fig = px.histogram(original_data, x='G3', nbins=20, 
                      title="Distribution of Final Grades (G3)",
                      color_discrete_sequence=['#667eea'])
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    st.plotly_chart(fig, use_container_width=True)

# PREDICTION DASHBOARD
elif page == "🎯 Prediction Dashboard":
    st.markdown("## 🎯 Student Grade Prediction")
    st.markdown("Enter student details below to get grade predictions from our AI models.")
    
    # Create input form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📚 Academic Information")
            g1 = st.slider("G1 (First Period Grade)", 0, 20, 12, help="Grade from first period")
            g2 = st.slider("G2 (Second Period Grade)", 0, 20, 12, help="Grade from second period")
            studytime = st.selectbox("Study Time", [1, 2, 3, 4], 
                                    format_func=lambda x: f"{x} ({'<2 hours' if x==1 else '2-5 hours' if x==2 else '5-10 hours' if x==3 else '>10 hours'})")
            failures = st.selectbox("Past Failures", [0, 1, 2, 3], help="Number of past class failures")
            absences = st.slider("Absences", 0, 50, 5, help="Number of school absences")
            
        with col2:
            st.markdown("### 👨‍👩‍👧‍👦 Family & Social")
            if 'Medu' in metadata['feature_names']:
                medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4], 
                                   format_func=lambda x: f"Level {x}")
            if 'Fedu' in metadata['feature_names']:
                fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4], 
                                   format_func=lambda x: f"Level {x}")
            if 'famrel' in metadata['feature_names']:
                famrel = st.slider("Family Relationship Quality", 1, 5, 4)
            if 'freetime' in metadata['feature_names']:
                freetime = st.slider("Free Time", 1, 5, 3)
            if 'goout' in metadata['feature_names']:
                goout = st.slider("Going Out with Friends", 1, 5, 3)
        
        submitted = st.form_submit_button("🚀 Predict Grade", use_container_width=True)
        
        if submitted:
            # Create input data
            input_data = {}
            
            # Add the values we collected
            input_data['G1'] = g1
            input_data['G2'] = g2
            input_data['studytime'] = studytime
            input_data['failures'] = failures
            input_data['absences'] = absences
            
            # Add other features with defaults
            for feature in metadata['feature_names']:
                if feature not in input_data:
                    if feature == 'Medu' and 'Medu' in metadata['feature_names']:
                        input_data[feature] = medu
                    elif feature == 'Fedu' and 'Fedu' in metadata['feature_names']:
                        input_data[feature] = fedu
                    elif feature == 'famrel' and 'famrel' in metadata['feature_names']:
                        input_data[feature] = famrel
                    elif feature == 'freetime' and 'freetime' in metadata['feature_names']:
                        input_data[feature] = freetime
                    elif feature == 'goout' and 'goout' in metadata['feature_names']:
                        input_data[feature] = goout
                    else:
                        # Use median value from original data for other features
                        if feature in original_data.columns:
                            if original_data[feature].dtype == 'object':
                                input_data[feature] = original_data[feature].mode()[0]
                            else:
                                 input_data[feature] = original_data[feature].median()

                        else:
                            input_data[feature] = 0
            
            # Create DataFrame
            input_df = pd.DataFrame([input_data])
            input_df = input_df[metadata['feature_names']]
            # Encode categorical features as in training
            input_df = pd.get_dummies(input_df)

# Align with training feature order and fill missing columns with 0
            input_df = input_df.reindex(columns=metadata['feature_names'], fill_value=0)


            
            # Make predictions
            rf_pred = rf_model.predict(input_df)[0]
            lr_pred = lr_model.predict(input_df)[0]
            
            # Display predictions
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class="prediction-box">
                    🌲 Random Forest Prediction<br>
                    <span style="font-size: 2rem;">{rf_pred:.1f}/20</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Performance category
                if rf_pred >= 16:
                    performance = "🎉 Excellent"
                    color = "#00f2fe"
                elif rf_pred >= 14:
                    performance = "😊 Good"
                    color = "#4facfe"
                elif rf_pred >= 12:
                    performance = "😐 Average"
                    color = "#f093fb"
                elif rf_pred >= 10:
                    performance = "😟 Below Average"
                    color = "#f5576c"
                else:
                    performance = "😰 Poor"
                    color = "#ff6b6b"
                
                st.markdown(f"""
                <div style="background: {color}; padding: 1rem; border-radius: 10px; color: white; text-align: center;">
                    <h3>{performance}</h3>
                    <p>Predicted Performance Level</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); 
                           padding: 2rem; border-radius: 15px; text-align: center; color: #333;">
                    📊 Linear Regression<br>
                    <span style="font-size: 2rem; font-weight: 600;">{lr_pred:.1f}/20</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Model comparison
                diff = abs(rf_pred - lr_pred)
                st.markdown(f"""
                <div class="success-box">
                    <h4>📈 Model Comparison</h4>
                    <p>Prediction Difference: {diff:.2f} points</p>
                    <p>Random Forest is typically more accurate due to its ability to capture complex patterns!</p>
                </div>
                """, unsafe_allow_html=True)

# MODEL EVALUATION DASHBOARD
elif page == "📊 Model Evaluation":
    st.markdown("## 📊 Model Performance Analysis")
    
    # Display metrics
    st.markdown("### 🎯 Model Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 📈 Linear Regression")
        lr_perf = metadata['model_performance']['linear_regression']
        st.metric("R² Score", f"{lr_perf['r2']:.4f}")
        st.metric("MSE", f"{lr_perf['mse']:.4f}")
        st.metric("RMSE", f"{lr_perf['rmse']:.4f}")
    
    with col2:
        st.markdown("#### 🌲 Random Forest")
        rf_perf = metadata['model_performance']['random_forest']
        st.metric("R² Score", f"{rf_perf['r2']:.4f}")
        st.metric("MSE", f"{rf_perf['mse']:.4f}")
        st.metric("RMSE", f"{rf_perf['rmse']:.4f}")
    
    with col3:
        st.markdown("#### 🎯 Tuned Random Forest")
        tuned_perf = metadata['model_performance']['tuned_random_forest']
        st.metric("R² Score", f"{tuned_perf['r2']:.4f}")
        st.metric("MSE", f"{tuned_perf['mse']:.4f}")
        st.metric("RMSE", f"{tuned_perf['rmse']:.4f}")
    
    # Performance comparison chart
    models = ['Linear Regression', 'Random Forest', 'Tuned Random Forest']
    r2_scores = [lr_perf['r2'], rf_perf['r2'], tuned_perf['r2']]
    mse_scores = [lr_perf['mse'], rf_perf['mse'], tuned_perf['mse']]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('R² Score Comparison', 'MSE Comparison'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(
        go.Bar(x=models, y=r2_scores, name="R² Score", 
               marker_color=['#ff6b6b', '#4facfe', '#00f2fe']),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=models, y=mse_scores, name="MSE", 
               marker_color=['#ff6b6b', '#4facfe', '#00f2fe']),
        row=1, col=2
    )
    
    fig.update_layout(
        title="Model Performance Comparison",
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Best parameters
    st.markdown("### ⚙️ Best Hyperparameters")
    best_params = metadata['best_params']
    
    params_col1, params_col2 = st.columns(2)
    
    with params_col1:
        for i, (param, value) in enumerate(best_params.items()):
            if i < len(best_params) // 2:
                st.write(f"**{param}**: {value}")
    
    with params_col2:
        for i, (param, value) in enumerate(best_params.items()):
            if i >= len(best_params) // 2:
                st.write(f"**{param}**: {value}")

# DEVELOPER TOOLS DASHBOARD
elif page == "🔧 Developer Tools":
    st.markdown("## 🔧 Developer Tools & Model Explainability")
    
    # Feature importance
    st.markdown("### 🎯 Feature Importance Analysis")
    
    feature_importance = rf_model.feature_importances_
    feature_names = metadata['feature_names']
    
    # Create feature importance dataframe
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=True)
    
    # Feature importance plot
    fig = px.bar(
        importance_df.tail(15), 
        x='Importance', 
        y='Feature',
        orientation='h',
        title="Top 15 Most Important Features",
        color='Importance',
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=600
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance table
    st.markdown("### 📊 Feature Importance Table")
    st.dataframe(
        importance_df.sort_values('Importance', ascending=False),
        use_container_width=True
    )
    
    # Interactive prediction explorer
    st.markdown("### 🔍 Interactive Prediction Explorer")
    st.markdown("See how changing different features affects the prediction:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Adjust Key Features:")
        g1_explore = st.slider("G1 (First Grade)", 0, 20, 12, key="explore_g1")
        g2_explore = st.slider("G2 (Second Grade)", 0, 20, 12, key="explore_g2")
        studytime_explore = st.slider("Study Time", 1, 4, 2, key="explore_studytime")
        failures_explore = st.slider("Past Failures", 0, 3, 0, key="explore_failures")
        absences_explore = st.slider("Absences", 0, 50, 5, key="explore_absences")
        
    with col2:
        # Create prediction with current values
        input_data_explore = {}
        input_data_explore['G1'] = g1_explore
        input_data_explore['G2'] = g2_explore
        input_data_explore['studytime'] = studytime_explore
        input_data_explore['failures'] = failures_explore
        input_data_explore['absences'] = absences_explore
        
        # Fill other features with median values
        for feature in metadata['feature_names']:
            if feature not in input_data_explore:
                if feature in original_data.columns:
                    input_data_explore[feature] = original_data[feature].median()
                else:
                    input_data_explore[feature] = 0
        
        input_df_explore = pd.DataFrame([input_data_explore])
        current_pred = rf_model.predict(input_df_explore)[0]
        
        st.markdown("#### Real-time Prediction:")
        st.markdown(f"""
        <div class="prediction-box">
            Current Prediction<br>
            <span style="font-size: 2.5rem;">{current_pred:.2f}/20</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Show prediction confidence
        # Create multiple predictions with slight variations to estimate uncertainty
        predictions = []
        for _ in range(10):
            noise = np.random.normal(0, 0.1, len(input_df_explore.columns))
            noisy_input = input_df_explore + noise
            pred = rf_model.predict(noisy_input)[0]
            predictions.append(pred)
        
        pred_std = np.std(predictions)
        st.markdown(f"""
        <div class="info-box">
            <h4>📊 Prediction Confidence</h4>
            <p>Standard Deviation: ±{pred_std:.2f}</p>
            <p>Confidence Range: {current_pred-pred_std:.1f} - {current_pred+pred_std:.1f}</p>
        </div>
        """, unsafe_allow_html=True)

# ABOUT THE MODELS PAGE
elif page == "📚 About the Models":
    st.markdown("## 📚 Understanding the Machine Learning Models")
    
    # Model explanations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📊 Multiple Linear Regression
        
        **What it does:**
        - Creates a linear relationship between features and target
        - Formula: y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
        
        **Strengths:**
        - ✅ Simple and interpretable
        - ✅ Fast training and prediction
        - ✅ Good baseline model
        - ✅ Works well with linear relationships
        
        **Limitations:**
        - ❌ Assumes linear relationships
        - ❌ Sensitive to outliers
        - ❌ Cannot capture complex patterns
        - ❌ Assumes feature independence
        """)
    
    with col2:
        st.markdown("""
        ### 🌲 Random Forest Regressor
        
        **What it does:**
        - Builds multiple decision trees (ensemble)
        - Each tree uses random subset of features
        - Final prediction = average of all trees
        
        **Strengths:**
        - ✅ Captures non-linear relationships
        - ✅ Handles feature interactions
        - ✅ Robust to outliers
        - ✅ Provides feature importance
        - ✅ Reduces overfitting
        
        **How it works:**
        - 🌳 Creates 100+ decision trees
        - 🎲 Each tree uses random features
        - 📊 Averages all predictions
        """)
    
    st.markdown("---")
    
    # Why Random Forest is better
    st.markdown("## 🚀 Why Random Forest Outperforms Linear Regression")
    
    reasons_col1, reasons_col2 = st.columns(2)
    
    with reasons_col1:
        st.markdown("""
        ### 🎯 Non-Linear Pattern Detection
        
        **Student performance is complex:**
        - Study time might have diminishing returns
        - Previous grades interact with study habits
        - Family support affects motivation non-linearly
        
        **Random Forest captures:**
        - Interaction effects between features
        - Threshold effects (e.g., study time > 5 hours)
        - Non-monotonic relationships
        """)
    
    with reasons_col2:
        st.markdown("""
        ### 🛡️ Robustness & Reliability
        
        **Handles messy real-world data:**
        - Outliers don't break the model
        - Missing values are handled gracefully
        - No assumptions about data distribution
        
        **Ensemble learning benefits:**
        - Reduces variance through averaging
        - Each tree votes on the prediction
        - More stable and reliable predictions
        """)
    
    # Performance visualization
    st.markdown("## 📈 Performance Comparison")
    
    # Create a visualization showing model performance
    metrics = ['R² Score', 'MSE', 'RMSE']
    lr_values = [metadata['model_performance']['linear_regression']['r2'],
                 metadata['model_performance']['linear_regression']['mse'],
                 metadata['model_performance']['linear_regression']['rmse']]
    rf_values = [metadata['model_performance']['tuned_random_forest']['r2'],
                 metadata['model_performance']['tuned_random_forest']['mse'],
                 metadata['model_performance']['tuned_random_forest']['rmse']]
    
    # Normalize MSE and RMSE for better visualization (lower is better, so invert)
    lr_values_norm = [lr_values[0], 1/lr_values[1] if lr_values[1] > 0 else 0, 1/lr_values[2] if lr_values[2] > 0 else 0]
    rf_values_norm = [rf_values[0], 1/rf_values[1] if rf_values[1] > 0 else 0, 1/rf_values[2] if rf_values[2] > 0 else 0]
    
    fig = go.Figure(data=[
        go.Bar(name='Linear Regression', x=metrics, y=lr_values_norm, 
               marker_color='#ff6b6b', opacity=0.8),
        go.Bar(name='Random Forest', x=metrics, y=rf_values_norm, 
               marker_color='#4facfe', opacity=0.8)
    ])
    
    fig.update_layout(
        title='Model Performance Comparison (Normalized)',
        xaxis_title='Metrics',
        yaxis_title='Performance (Higher = Better)',
        barmode='group',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Technical details
    st.markdown("## 🔧 Technical Implementation")
    
    tech_col1, tech_col2 = st.columns(2)
    
    with tech_col1:
        st.markdown("""
        ### 🛠️ Data Preprocessing
        
        **Steps taken:**
        1. **Data Loading**: UCI Student Performance dataset
        2. **Categorical Encoding**: Label encoding for categorical variables
        3. **Feature Selection**: Removed target variable (G3)
        4. **Train-Test Split**: 80% train, 20% test
        5. **No scaling needed**: Tree-based models are scale-invariant
        """)
    
    with tech_col2:
        st.markdown("""
        ### ⚙️ Model Configuration
        
        **Random Forest Parameters:**
        - **n_estimators**: 100-150 trees
        - **max_depth**: 8-12 levels
        - **min_samples_split**: 2-5 samples
        - **min_samples_leaf**: 1-2 samples
        - **random_state**: 42 (reproducibility)
        """)
    
    # Deployment info
    st.markdown("## 🚀 Deployment & Usage")
    
    st.markdown("""
    ### 💻 Local Development
    ```bash
    # Install dependencies
    pip install -r requirements.txt
    
    # Run the analysis
    python student_performance_analysis.py
    
    # Start the web app
    streamlit run app.py
    ```
    
    ### ☁️ Cloud Deployment Options
    - **Streamlit Cloud**: Connect GitHub repo for free hosting
    - **Heroku**: Deploy with Procfile and requirements.txt
    - **Render**: Automatic deployments from GitHub
    - **Google Cloud Run**: Containerized deployment
    - **AWS EC2**: Full control deployment
    """)
    
    st.markdown("""
    <div class="success-box">
        <h3>🎉 Project Complete!</h3>
        <p>This production-ready ML system demonstrates:</p>
        <ul>
            <li>✅ Complete data science pipeline</li>
            <li>✅ Model comparison and evaluation</li>
            <li>✅ Professional web application</li>
            <li>✅ Real-time predictions</li>
            <li>✅ Model explainability</li>
            <li>✅ Production deployment ready</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Sidebar information
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Info")
st.sidebar.write(f"**Students**: {len(original_data) if original_data is not None else 'N/A'}")
st.sidebar.write(f"**Features**: {len(metadata['feature_names']) if metadata else 'N/A'}")
st.sidebar.write(f"**Target**: Final Grade (G3)")

st.sidebar.markdown("### 🤖 Models")
st.sidebar.write("📈 Linear Regression")
st.sidebar.write("🌲 Random Forest")
st.sidebar.write("⚙️ Hyperparameter Tuned")

st.sidebar.markdown("### 📈 Performance")
if metadata:
    best_r2 = metadata['model_performance']['tuned_random_forest']['r2']
    st.sidebar.write(f"**Best R² Score**: {best_r2:.3f}")
    st.sidebar.write(f"**Accuracy**: {best_r2*100:.1f}%")

st.sidebar.markdown("---")
st.sidebar.markdown("**🎓 Built for Education**")
st.sidebar.markdown("*Predicting student success with AI*")