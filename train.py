"""
Train Titanic Survival Prediction Model

Main training script that:
1. Loads and splits data
2. Preprocesses features
3. Trains neural network
4. Evaluates performance
5. Saves model

Run: python train.py
"""

import os
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pickle

from utils.preprocessing import TitanicPreprocessor, prepare_data
from utils.model import TitanicClassifier, save_model
from utils.training import train_model, evaluate_model, get_device


def plot_history(history, save_path='models/training_history.png'):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Metrics
    axes[1].plot(history['val_accuracy'], label='Accuracy', linewidth=2)
    axes[1].plot(history['val_f1'], label='F1 Score', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Score', fontsize=12)
    axes[1].set_title('Metrics', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Plot saved to {save_path}")


def main():
    """Main training function"""

    print("=" * 70)
    print(" " * 15 + "TITANIC SURVIVAL PREDICTION")
    print(" " * 20 + "Model Training")
    print("=" * 70)

    # Set seeds
    torch.manual_seed(42)
    np.random.seed(42)

    # Create directories
    os.makedirs('models', exist_ok=True)

    # ======================================
    # STEP 1: Load Data
    # ======================================
    print("\n[1/7] Loading data...")
    print("-" * 70)

    df = pd.read_csv('data/train.csv')
    print(f"   ✓ Loaded {len(df)} passengers")
    print(f"   ✓ Features: {len(df.columns)}")
    print(f"   ✓ Survival rate: {df['Survived'].mean():.1%}")

    # ======================================
    # STEP 2: Split Data
    # ======================================
    print("\n[2/7] Splitting data...")
    print("-" * 70)

    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df['Survived']
    )

    print(f"   ✓ Training: {len(train_df)} samples")
    print(f"   ✓ Validation: {len(val_df)} samples")

    # ======================================
    # STEP 3: Preprocess
    # ======================================
    print("\n[3/7] Preprocessing...")
    print("-" * 70)

    preprocessor = TitanicPreprocessor()

    print("\n   Training set:")
    X_train, y_train, preprocessor = prepare_data(train_df, preprocessor, is_train=True)

    print("\n   Validation set:")
    # For validation, we need to extract y before preprocessing
    y_val = val_df['Survived'].values
    X_val, _ = prepare_data(val_df, preprocessor, is_train=False)

    print(f"\n   ✓ Features: {X_train.shape[1]}")
    print(f"   ✓ Training samples: {X_train.shape[0]}")
    print(f"   ✓ Validation samples: {X_val.shape[0]}")

    # ======================================
    # STEP 4: Initialize Model
    # ======================================
    print("\n[4/7] Initializing model...")
    print("-" * 70)

    device = get_device()
    input_dim = X_train.shape[1]

    model = TitanicClassifier(
        input_dim=input_dim,
        hidden_dims=[64, 32, 16],
        dropout_rate=0.3
    )
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Input dim: {input_dim}")
    print(f"   ✓ Parameters: {total_params:,}")

    # ======================================
    # STEP 5: Train
    # ======================================
    print("\n[5/7] Training...")
    print("-" * 70)
    print("   Configuration:")
    print("   • Epochs: 100 (with early stopping)")
    print("   • Batch size: 32")
    print("   • Learning rate: 0.001")
    print("   • Optimizer: Adam")
    print("-" * 70)

    history = train_model(
        model, X_train, y_train, X_val, y_val,
        epochs=100, batch_size=32, learning_rate=0.001,
        device=device, patience=15, verbose=True
    )

    print("-" * 70)
    print("   ✓ Training complete!")

    # ======================================
    # STEP 6: Evaluate
    # ======================================
    print("\n[6/7] Evaluating...")
    print("-" * 70)

    val_metrics, val_preds, val_probs = evaluate_model(model, X_val, y_val, device)

    print("\n   Performance:")
    print(f"   • Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"   • Precision: {val_metrics['precision']:.4f}")
    print(f"   • Recall:    {val_metrics['recall']:.4f}")
    print(f"   • F1 Score:  {val_metrics['f1']:.4f}")
    print(f"   • ROC AUC:   {val_metrics['roc_auc']:.4f}")

    # ======================================
    # STEP 7: Save
    # ======================================
    print("\n[7/7] Saving...")
    print("-" * 70)

    # Save model
    save_model(model, 'models/titanic_model.pth', input_dim=input_dim)

    # Save preprocessor
    with open('models/preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    print("   ✓ Preprocessor saved to models/preprocessor.pkl")

    # Save plot
    plot_history(history)

    # Final summary
    print("\n" + "=" * 70)
    print(" " * 20 + "TRAINING SUMMARY")
    print("=" * 70)

    print(f"\n📊 Performance:")
    print(f"   Accuracy:  {val_metrics['accuracy']:.2%}")
    print(f"   F1 Score:  {val_metrics['f1']:.4f}")
    print(f"   ROC AUC:   {val_metrics['roc_auc']:.4f}")

    print(f"\n🎯 Details:")
    print(f"   Device:    {device}")
    print(f"   Epochs:    {len(history['train_loss'])}")
    print(f"   Best loss: {min(history['val_loss']):.4f}")

    print(f"\n📁 Saved:")
    print(f"   • models/titanic_model.pth")
    print(f"   • models/preprocessor.pkl")
    print(f"   • models/training_history.png")

    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("\n💡 Next: streamlit run ds_app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()