
import torch
import torch.nn as nn


class TitanicClassifier(nn.Module):


    def __init__(self, input_dim, hidden_dims=[64, 32, 16], dropout_rate=0.3):

        super(TitanicClassifier, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            # Linear transformation
            layers.append(nn.Linear(prev_dim, hidden_dim))
            # Batch normalization
            layers.append(nn.BatchNorm1d(hidden_dim))
            # ReLU activation
            layers.append(nn.ReLU())
            # Dropout
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, 1))

        # Combine all layers
        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def forward(self, x):

        return self.network(x)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def predict_proba(self, x):
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
        return probs

    def predict(self, x, threshold=0.5):
        probs = self.predict_proba(x)
        return (probs >= threshold).float()


def save_model(model, path, input_dim=None, hidden_dims=None, dropout_rate=None):

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'input_dim': input_dim or model.input_dim,
        'hidden_dims': hidden_dims or model.hidden_dims,
        'dropout_rate': dropout_rate or model.dropout_rate,
        'model_class': model.__class__.__name__
    }

    torch.save(checkpoint, path)
    print(f"✓ Model saved to {path}")


def load_model(path, device='cpu'):

    checkpoint = torch.load(path, map_location=device)

    model = TitanicClassifier(
        input_dim=checkpoint['input_dim'],
        hidden_dims=checkpoint['hidden_dims'],
        dropout_rate=checkpoint['dropout_rate']
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"✓ Model loaded from {path}")
    return model