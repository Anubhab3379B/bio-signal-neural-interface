"""
Attention-Based Intent Classifier

This module implements attention mechanisms for bio-signal intent classification.
Attention provides both better performance and interpretability.

UPGRADE BENEFITS:
- See which parts of signal the model focuses on
- Better accuracy on complex patterns
- Interpretable predictions (explainable AI)
- State-of-the-art architecture
"""

import torch  # PyTorch for neural networks
import torch.nn as nn  # Neural network modules
import torch.nn.functional as F  # Neural network functions
import numpy as np  # Numerical operations
from typing import Tuple, Optional  # Type hints


class SelfAttention(nn.Module):
    """
    Self-Attention mechanism for sequences.
    
    HOW IT WORKS:
    1. Each time step looks at all other time steps
    2. Computes attention scores (how much to focus on each)
    3. Weighted average based on attention scores
    
    BENEFITS:
    - Captures long-range dependencies
    - Shows which parts of signal are important
    - More expressive than convolution or recurrence
    """
    
    def __init__(self, input_dim: int, attention_dim: int = 64):
        """
        Initialize self-attention layer.
        
        Args:
            input_dim: Dimension of input features
            attention_dim: Internal attention dimension
        """
        super(SelfAttention, self).__init__()
        
        # Query, Key, Value projections
        # These are the standard components of attention
        self.query = nn.Linear(input_dim, attention_dim)
        self.key = nn.Linear(input_dim, attention_dim)
        self.value = nn.Linear(input_dim, attention_dim)
        
        # Scale factor for stable gradients
        self.scale = np.sqrt(attention_dim)
        
        # Output projection
        self.out_proj = nn.Linear(attention_dim, input_dim)
    
    def forward(self, x):
        """
        Forward pass with self-attention.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_dim)
        
        Returns:
            output: Attended features (batch_size, sequence_length, input_dim)
            attention_weights: Attention scores for visualization
        
        Line-by-line explanation:
        """
        # Get batch size and sequence length
        batch_size, seq_len, _ = x.shape
        
        # Compute Query, Key, Value
        # Q: What am I looking for?
        # K: What do I contain?
        # V: What do I output if selected?
        Q = self.query(x)  # (batch, seq_len, attention_dim)
        K = self.key(x)    # (batch, seq_len, attention_dim)
        V = self.value(x)  # (batch, seq_len, attention_dim)
        
        # Compute attention scores: QK^T / sqrt(d)
        # This measures similarity between query and keys
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        # Shape: (batch, seq_len, seq_len)
        
        # Apply softmax to get attention weights
        # Each row sums to 1 (probability distribution)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention weights to values
        # This creates a weighted sum of values
        attended = torch.matmul(attention_weights, V)
        # Shape: (batch, seq_len, attention_dim)
        
        # Project back to input dimension
        output = self.out_proj(attended)
        
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention: Multiple attention mechanisms in parallel.
    
    WHY MULTIPLE HEADS?
    - Different heads can focus on different patterns
    - Head 1 might focus on onset
    - Head 2 might focus on peak  
    - Head 3 might focus on offset
    - Ensemble of attention patterns
    """
    
    def __init__(self, input_dim: int, num_heads: int = 4, dropout: float = 0.1):
        """
        Initialize multi-head attention.
        
        Args:
            input_dim: Dimension of input features
            num_heads: Number of parallel attention heads
            dropout: Dropout rate for regularization
        """
        super(MultiHeadAttention, self).__init__()
        
        assert input_dim % num_heads == 0, "input_dim must be divisible by num_heads"
        
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        
        # Projections for all heads combined
        self.q_linear = nn.Linear(input_dim, input_dim)
        self.k_linear = nn.Linear(input_dim, input_dim)
        self.v_linear = nn.Linear(input_dim, input_dim)
        
        # Output projection
        self.out_proj = nn.Linear(input_dim, input_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Scale factor
        self.scale = np.sqrt(self.head_dim)
    
    def forward(self, x):
        """
        Forward pass with multi-head attention.
        
        Args:
            x: Input (batch_size, seq_len, input_dim)
        
        Returns:
            output: Multi-head attended output
            attention_weights: Average attention across heads
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections
        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)
        
        # Reshape for multi-head attention
        # Split input_dim into (num_heads, head_dim)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # Shape: (batch, num_heads, seq_len, head_dim)
        
        # Compute attention scores for each head
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        # Shape: (batch, num_heads, seq_len, seq_len)
        
        # Softmax for attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)
        # Shape: (batch, num_heads, seq_len, head_dim)
        
        # Concatenate heads
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch_size, seq_len, self.input_dim)
        
        # Final projection
        output = self.out_proj(attended)
        
        # Average attention weights across heads for visualization
        avg_attention = attention_weights.mean(dim=1)
        
        return output, avg_attention


class AttentionIntentClassifier(nn.Module):
    """
    Complete intent classifier with attention mechanisms.
    
    ARCHITECTURE:
    1. Embedding layer (project features to hidden dim)
    2. Multiple attention layers
    3. Global pooling across time
    4. Classification head
    
    ADVANTAGES:
    - Sees entire sequence context
    - Focuses on important parts automatically
    - Provides interpretable attention weights
    - State-of-the-art performance
    """
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_classes: int = 5, num_heads: int = 4, 
                 num_layers: int = 2, dropout: float = 0.1):
        """
        Initialize attention-based classifier.
        
        Args:
            input_size: Number of features per time step
            hidden_size: Hidden dimension (must be divisible by num_heads)
            num_classes: Number of intent classes
            num_heads: Number of attention heads
            num_layers: Number of attention layers
            dropout: Dropout rate
        """
        super(AttentionIntentClassifier, self).__init__()
        
        # Input projection
        self.input_proj = nn.Linear(input_size, hidden_size)
        
        # Positional encoding (so model knows temporal order)
        # Unlike transformers which have no inherent order,
        # we add position information
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 1000, hidden_size) * 0.02  # Max 1000 time steps
        )
        
        # Stack of attention layers
        self.attention_layers = nn.ModuleList([
            MultiHeadAttention(hidden_size, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Feed-forward networks after each attention
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size * 4, hidden_size),
                nn.Dropout(dropout)
            )
            for _ in range(num_layers)
        ])
        
        # Layer normalization for each layer
        self.norm_layers = nn.ModuleList([
            nn.LayerNorm(hidden_size)
            for _ in range(num_layers * 2)  # 2 per layer (attention + ffn)
        ])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        # Store attention weights for visualization
        self.attention_weights = []
    
    def forward(self, x):
        """
        Forward pass through attention classifier.
        
        Args:
            x: Input (batch_size, seq_len, input_size)
        
        Returns:
            logits: Classification logits
        """
        batch_size, seq_len, _ = x.shape
        
        # Clear previous attention weights
        self.attention_weights = []
        
        # Project input to hidden dimension
        x = self.input_proj(x)
        
        # Add positional encoding
        x = x + self.positional_encoding[:, :seq_len, :]
        
        # Pass through attention layers
        for idx, (attn_layer, ffn_layer) in enumerate(zip(self.attention_layers, self.ffn_layers)):
            # Attention with residual connection and layer norm
            attn_out, attn_weights = attn_layer(x)
            x = self.norm_layers[idx * 2](x + attn_out)
            
            # Store attention weights
            self.attention_weights.append(attn_weights.detach())
            
            # Feed-forward with residual connection and layer norm
            ffn_out = ffn_layer(x)
            x = self.norm_layers[idx * 2 + 1](x + ffn_out)
        
        # Global average pooling across time
        # This summarizes the entire sequence
        pooled = x.mean(dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits
    
    def get_attention_maps(self):
        """
        Get attention weights for visualization.
        
        Returns:
            List of attention weight tensors, one per layer
        """
        return self.attention_weights


def visualize_attention(attention_weights: torch.Tensor, 
                       signal: Optional[np.ndarray] = None):
    """
    Visualize attention weights over time.
    
    Shows which parts of the signal the model focuses on.
    
    Args:
        attention_weights: Attention tensor (seq_len, seq_len)
        signal: Optional original signal to overlay
    """
    import matplotlib.pyplot as plt
    
    # Convert to numpy
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.cpu().numpy()
    
    # Create figure
    if signal is not None:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot signal
        ax1 = axes[0]
        ax1.plot(signal, linewidth=1)
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Amplitude')
        ax1.set_title('Input Signal')
        ax1.grid(True, alpha=0.3)
        
        # Plot attention
        ax2 = axes[1]
    else:
        fig, ax2 = plt.subplots(figsize=(10, 8))
    
    # Heatmap of attention weights
    im = ax2.imshow(attention_weights, cmap='hot', aspect='auto')
    ax2.set_xlabel('Key Position')
    ax2.set_ylabel('Query Position')
    ax2.set_title('Attention Weights (Darker = Higher Attention)')
    plt.colorbar(im, ax=ax2, label='Attention Score')
    
    plt.tight_layout()
    plt.show()


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Attention-Based Model Demo")
    print("=" * 60)
    
    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("\n1. Creating attention-based classifier...")
    model = AttentionIntentClassifier(
        input_size=15,
        hidden_size=64,
        num_classes=5,
        num_heads=4,
        num_layers=2
    )
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    print("\n2. Creating synthetic data...")
    # Create batch of sequences
    batch_size = 16
    seq_len = 100
    input_size = 15
    
    X = torch.randn(batch_size, seq_len, input_size)
    y = torch.randint(0, 5, (batch_size,))
    
    print(f"Input shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    print("\n3. Forward pass...")
    logits = model(X)
    print(f"Output shape: {logits.shape}")
    
    # Get predictions
    predictions = torch.argmax(logits, dim=1)
    print(f"Predictions: {predictions[:5].numpy()}")
    print(f"True labels: {y[:5].numpy()}")
    
    print("\n4. Extracting attention weights...")
    attention_maps = model.get_attention_maps()
    print(f"Number of attention layers: {len(attention_maps)}")
    print(f"Attention shape (layer 0): {attention_maps[0].shape}")
    
    print("\n5. Training for a few epochs...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(10):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 2 == 0:
            # Check accuracy
            with torch.no_grad():
                preds = torch.argmax(outputs, dim=1)
                acc = (preds == y).float().mean()
            print(f"Epoch {epoch+1}/10, Loss: {loss.item():.4f}, Acc: {acc.item():.2%}")
    
    print("\n6. Visualizing attention (single example)...")
    model.eval()
    with torch.no_grad():
        # Single example
        single_input = X[0:1]
        _ = model(single_input)
        
        # Get attention from first layer
        attn = model.get_attention_maps()[0][0]  # First sample, first layer
        
        print(f"Attention map shape: {attn.shape}")
        print("\nAttention statistics:")
        print(f"  Mean: {attn.mean():.4f}")
        print(f"  Max: {attn.max():.4f}")
        print(f"  Min: {attn.min():.4f}")
    
    # Optionally visualize (requires matplotlib)
    try:
        print("\n7. Creating attention visualization...")
        visualize_attention(attn, signal=X[0, :, 0].numpy())
    except:
        print("Visualization skipped (matplotlib may not be available)")
    
    print("\n" + "=" * 60)
    print("Key Takeaways:")
    print("- Attention shows which parts of signal are important")
    print("- Multi-head attention captures multiple patterns")
    print("- Provides interpretability (explainable AI)")
    print("- State-of-the-art architecture for sequences")
    print("=" * 60)
