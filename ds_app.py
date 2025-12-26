"""
Streamlit Inference App

Interactive web interface for Titanic survival prediction

"""

import streamlit as st
import pandas as pd
import torch
import pickle
import plotly.graph_objects as go
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_curve, auc
)
import sys
import os

sys.path.append(os.path.dirname(__file__))
from utils.model import load_model
from utils.training import get_device

# Page config
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# Title
st.markdown("# 🚢 Titanic Survival Prediction")
st.markdown("**Predict passenger survival using deep learning**")
st.markdown("---")


def load_trained_model(model_path, preprocessor_path):
    """Load model and preprocessor"""
    try:
        device = get_device()
        model = load_model(model_path, device)

        with open(preprocessor_path, 'rb') as f:
            preprocessor = pickle.load(f)

        return model, preprocessor, device
    except Exception as e:
        st.error(f"Error: {e}")
        return None, None, None


def make_predictions(model, preprocessor, df, device):
    """Make predictions"""
    X = preprocessor.transform(df.drop('Survived', axis=1, errors='ignore'))
    X_tensor = torch.FloatTensor(X.values).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits.squeeze())
        preds = (probs >= 0.5).float()

    return preds.cpu().numpy(), probs.cpu().numpy()


def plot_confusion_matrix(y_true, y_pred):
    """Confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Died', 'Survived'],
        y=['Died', 'Survived'],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 20}
    ))

    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        width=500,
        height=500
    )

    return fig


def plot_roc_curve(y_true, y_probs):
    """ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC (AUC = {roc_auc:.3f})',
        line=dict(color='blue', width=2)
    ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random',
        line=dict(color='red', width=2, dash='dash')
    ))

    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        width=600,
        height=500
    )

    return fig


def main():
    """Main app"""

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("1. Load Model")
        model_path = st.text_input("Model Path", "models/titanic_model.pth")
        preprocessor_path = st.text_input("Preprocessor Path", "models/preprocessor.pkl")

        load_btn = st.button("🔄 Load Model", type="primary")

        st.subheader("2. Load Dataset")
        uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

        run_btn = st.button("🚀 Run Inference", type="primary")

    # Session state
    if 'model' not in st.session_state:
        st.session_state.model = None
        st.session_state.preprocessor = None
        st.session_state.device = None

    # Load model
    if load_btn:
        with st.spinner("Loading..."):
            model, preprocessor, device = load_trained_model(model_path, preprocessor_path)

            if model is not None:
                st.session_state.model = model
                st.session_state.preprocessor = preprocessor
                st.session_state.device = device
                st.success(f"✅ Model loaded on {device}!")

    # Run inference
    if run_btn and uploaded_file is not None:
        if st.session_state.model is None:
            st.error("❌ Load model first!")
        else:
            df = pd.read_csv(uploaded_file)

            # Info
            st.subheader("📊 Dataset")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Samples", len(df))
            with col2:
                st.metric("Features", len(df.columns))
            with col3:
                if 'Survived' in df.columns:
                    st.metric("Survival", f"{df['Survived'].mean():.2%}")
            with col4:
                st.metric("Device", str(st.session_state.device).upper())

            # Predict
            with st.spinner("Predicting..."):
                preds, probs = make_predictions(
                    st.session_state.model,
                    st.session_state.preprocessor,
                    df,
                    st.session_state.device
                )

            st.markdown("---")
            st.subheader("🎯 Results")

            if 'Survived' in df.columns:
                y_true = df['Survived'].values

                # Metrics
                st.markdown("### 📈 Metrics")
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Accuracy", f"{accuracy_score(y_true, preds):.4f}")
                with col2:
                    st.metric("Precision", f"{precision_score(y_true, preds):.4f}")
                with col3:
                    st.metric("Recall", f"{recall_score(y_true, preds):.4f}")
                with col4:
                    st.metric("F1 Score", f"{f1_score(y_true, preds):.4f}")

                # Plots
                st.markdown("### 📊 Visualizations")
                col1, col2 = st.columns(2)

                with col1:
                    fig_cm = plot_confusion_matrix(y_true, preds)
                    st.plotly_chart(fig_cm, use_container_width=True)

                with col2:
                    fig_roc = plot_roc_curve(y_true, probs)
                    st.plotly_chart(fig_roc, use_container_width=True)

            # Table
            st.markdown("### 🔍 Predictions")
            results_df = df.copy()
            results_df['Predicted'] = preds.astype(int)
            results_df['Probability'] = probs

            if 'Survived' in df.columns:
                results_df['Correct'] = (results_df['Survived'] == results_df['Predicted'])

            st.dataframe(results_df.head(20))

            # Download
            csv = results_df.to_csv(index=False)
            st.download_button(
                "📥 Download",
                csv,
                "predictions.csv",
                "text/csv"
            )

    # Instructions
    if st.session_state.model is None:
        st.info("""
        ### 🚀 Getting Started

        1. Click "Load Model"
        2. Upload CSV file
        3. Click "Run Inference"

        Train model first: `python train.py`
        """)


if __name__ == "__main__":
    main()