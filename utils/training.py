"""
Training and Evaluation Utilities

Supports:
- Apple Silicon (M1/M2/M3)
- NVIDIA GPUs (CUDA)
- CPU fallback
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)


def get_device():

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("  ✓ Using Apple Silicon (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  ✓ Using NVIDIA GPU: {gpu_name}")
        print(f"  ✓ GPU Memory: {gpu_memory:.2f} GB")
    else:
        device = torch.device("cpu")
        print("  ⚠ Using CPU (no GPU detected)")

    return device


def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()
    total_loss = 0

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_X).squeeze()
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def validate(model, val_loader, criterion, device):

    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            total_loss += loss.item()

            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    return avg_loss, accuracy, precision, recall, f1


def train_model(model, X_train, y_train, X_val, y_val,
                epochs=100, batch_size=32, learning_rate=0.001,
                device=None, patience=15, verbose=True):
    """
    Complete training loop with early stopping

    Args:
        model: Neural network
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        epochs: Maximum epochs (default 100)
        batch_size: Batch size (default 32)
        learning_rate: Learning rate (default 0.001)
        device: Device (auto-detected if None)
        patience: Early stopping patience (default 15)
        verbose: Print progress

    Returns:
        dict: Training history
    """
    if device is None:
        device = get_device()

    # Create datasets
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val)
    )

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Loss and optimizer
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': []
    }

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    model.to(device)

    if verbose:
        print(f"  Device: {device}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {learning_rate}")

    # Training loop
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1 = validate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['val_precision'].append(val_prec)
        history['val_recall'].append(val_rec)
        history['val_f1'].append(val_f1)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"\n  Epoch {epoch + 1:3d}/{epochs}")
            print(f"    Train Loss: {train_loss:.4f}")
            print(f"    Val Loss:   {val_loss:.4f}")
            print(f"    Accuracy:   {val_acc:.4f}")
            print(f"    Precision:  {val_prec:.4f}")
            print(f"    Recall:     {val_rec:.4f}")
            print(f"    F1 Score:   {val_f1:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"\n  ⚠ Early stopping at epoch {epoch + 1}")
                break

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return history


def evaluate_model(model, X, y, device=None):
    if device is None:
        device = get_device()

    model.eval()
    model.to(device)

    X_tensor = torch.FloatTensor(X).to(device)

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits.squeeze())
        preds = (probs >= 0.5).float()

        probs = probs.cpu().numpy()
        preds = preds.cpu().numpy()

    metrics = {
        'accuracy': accuracy_score(y, preds),
        'precision': precision_score(y, preds, zero_division=0),
        'recall': recall_score(y, preds, zero_division=0),
        'f1': f1_score(y, preds, zero_division=0),
        'roc_auc': roc_auc_score(y, probs) if len(np.unique(y)) > 1 else 0.0
    }

    return metrics, preds, probs