# Provided proper attribution is provided, Google hereby grants permission to

**Type:** Research paper (99% confidence)


---

## TL;DR
The Transformer architecture relies entirely on attention mechanisms, eliminating recurrence and convolutions for sequence modeling tasks.

---

## Summary
This paper introduces the Transformer, a novel neural network architecture for sequence-to-sequence tasks that replaces recurrent and convolutional layers entirely with attention mechanisms. The model uses a multi-head self-attention mechanism in both encoder and decoder stacks, allowing the model to capture dependencies between input and output sequences without regard to their distance.

The Transformer was developed by researchers at Google Brain, Google Research, and the University of Toronto. The architecture enables significantly more parallelization during training compared to recurrent models, making it more efficient to train on modern hardware.

The paper demonstrates the effectiveness of the Transformer on machine translation tasks, achieving state-of-the-art results. The model's reliance purely on attention mechanisms represents a fundamental shift in how sequence transduction tasks are approached, moving away from the RNN/LSTM paradigm that had dominated the field.

---

## Key contributions
- Introduction of the Transformer architecture, the first sequence-to-sequence model based entirely on attention mechanisms, removing recurrence and convolutions
- Development of the multi-head attention mechanism, enabling the model to jointly attend to information from different representation subspaces
- Demonstration of superior performance on machine translation benchmarks while enabling greater training parallelization than recurrent architectures
- The work was produced through collaboration between Google Brain, Google Research, and the University of Toronto researchers

---

## State of the art
Sequence transduction (including machine translation) was dominated by recurrent and convolutional neural network architectures featuring encoder-decoder frameworks, with attention mechanisms used as an auxiliary component to connect encoder and decoder states. Training these models was computationally expensive and difficult to parallelize due to their sequential nature.

Gap: Prior state-of-the-art models relied on recurrence or convolutions, making them inherently sequential and costly to train, with attention used only as a supplementary mechanism rather than the sole basis for modeling dependencies.

**Position:** This paper introduces the Transformer, a novel architecture that relies entirely on attention mechanisms, eliminating recurrence and convolutions, achieving superior translation quality with significantly greater parallelizability and reduced training time compared to all prior approaches.

---

## Methodology
The Transformer — a sequence-to-sequence model architecture that relies entirely on self-attention mechanisms, replacing recurrent and convolutional layers. The encoder maps input sequences to continuous representations using stacked self-attention and feed-forward layers, while the decoder auto-regressively generates output sequences one element at a time, attending to both previously generated tokens and encoder outputs.

### Architecture
- Encoder-decoder structure
- Encoder: N = 6 identical layers, each with (1) multi-head self-attention and (2) position-wise feed-forward network; residual connections + layer normalization around each sub-layer
- Decoder: N = 6 identical layers (full details not fully provided in excerpts, but mirrors encoder with additional cross-attention sub-layer)
- All sub-layers and embedding layers produce outputs of dimension d_model = 512
- Base model and "big model" variants described (big model details in Table 3, not fully quoted here)

### Datasets
- WMT 2014 English-German: ~4.5 million sentence pairs; byte-pair encoding with shared source-target vocabulary of ~37,000 tokens
- WMT 2014 English-French: ~36 million sentence pairs; word-piece vocabulary of 32,000 tokens

### Training setup
- Hardware: 8 NVIDIA P100 GPUs (single machine)
- Optimizer: Adam with β1 = 0.9, β2 = 0.98, ε = 10⁻⁹
- Learning rate schedule: linear warmup then inverse square root decay — lrate = d_model^(−0.5) · min(step_num^(−0.5), step_num · warmup_steps^(−1.5))
- Batch size: ~25,000 source tokens and ~25,000 target tokens per batch (batched by approximate sequence length)
- Base model: 100,000 steps (~12 hours, ~0.4 seconds/step)
- Big model: 300,000 steps (~3.5 days, ~1.0 second/step)

### Evaluation setup
Not specified in the provided excerpts

---

## Results
The Transformer achieves state-of-the-art BLEU scores on two WMT 2014 machine translation tasks using an architecture based solely on attention mechanisms, without recurrence or convolutions. It outperforms all prior models including ensembles on English-to-German, and sets a new single-model record on English-to-French. It also generalizes successfully to English constituency parsing.

### Metrics
- BLEU: 28.4 on WMT 2014 English-to-German translation
- BLEU: 41.8 on WMT 2014 English-to-French translation
- Training time: 3.5 days on 8 GPUs (for English-to-French model)

### Limitations
- Generation remains sequential (noted as a future research goal to address)
- Handling large inputs/outputs (e.g., images, audio, video) requires investigation of local/restricted attention mechanisms

### Ablations
Not reported in paper (not present in the provided excerpts)

---

# Replication Guide: "Attention Is All You Need" (Vaswani et al., 2017)

## Replication guide
Source: Vaswani et al., 2017 — "Attention Is All You Need" (NeurIPS 2017). No standalone official code; original implementation is in TensorFlow tensor2tensor.

---

### Installation

```bash
pip install torch torchvision numpy matplotlib sentencepiece datasets sacrebleu tqdm
```

---

### Core Implementation

```python
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Scaled Dot-Product Attention ──────────────────────────────────────────────
# Section 3.2.1: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q : (..., seq_q, d_k)
    K : (..., seq_k, d_k)
    V : (..., seq_k, d_v)
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # paper eq. 1
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    return torch.matmul(attn_weights, V), attn_weights


# ── Multi-Head Attention ──────────────────────────────────────────────────────
# Section 3.2.2
# h = 8 heads, d_model = 512  →  d_k = d_v = d_model / h = 64

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, h=8):
        super().__init__()
        assert d_model % h == 0
        self.h      = h                       # number of heads (paper: 8)
        self.d_k    = d_model // h            # 64 per head
        self.d_v    = d_model // h            # 64 per head
        self.d_model = d_model                # 512

        # Paper: separate W^Q, W^K, W^V matrices for each head
        # Implemented efficiently as one large linear projection
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)  # W^O

    def split_heads(self, x):
        """(batch, seq, d_model) → (batch, h, seq, d_k)"""
        B, S, _ = x.size()
        x = x.view(B, S, self.h, self.d_k)
        return x.transpose(1, 2)

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)

        Q = self.split_heads(self.W_Q(Q))   # (B, h, seq_q, d_k)
        K = self.split_heads(self.W_K(K))   # (B, h, seq_k, d_k)
        V = self.split_heads(self.W_V(V))   # (B, h, seq_k, d_v)

        x, attn = scaled_dot_product_attention(Q, K, V, mask)  # (B, h, seq_q, d_v)

        # Concat heads then project
        x = x.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_O(x), attn


# ── Position-wise Feed-Forward Network ───────────────────────────────────────
# Section 3.3: FFN(x) = max(0, xW1 + b1)W2 + b2
# d_ff = 2048 (paper)

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)   # W1 / b1
        self.linear2 = nn.Linear(d_ff, d_model)   # W2 / b2
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ── Positional Encoding ───────────────────────────────────────────────────────
# Section 3.5: PE(pos,2i) = sin(pos/10000^(2i/d_model))
#              PE(pos,2i+1)= cos(pos/10000^(2i/d_model))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                         # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ── Layer Norm + Residual Sublayer Wrapper ────────────────────────────────────
# Section 3.1: LayerNorm(x + Sublayer(x))

class SublayerConnection(nn.Module):
    def __init__(self, d_model=512, dropout=0.1):
        super().__init__()
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))  # pre-norm variant


# ── Encoder Layer ─────────────────────────────────────────────────────────────
# Section 3.1: two sub-layers — (1) multi-head self-attention, (2) FFN

class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h)
        self.ffn       = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayer  = nn.ModuleList([
            SublayerConnection(d_model, dropout),
            SublayerConnection(d_model, dropout),
        ])

    def forward(self, x, src_mask=None):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, src_mask)[0])
        x = self.sublayer[1](x, self.ffn)
        return x


# ── Decoder Layer ─────────────────────────────────────────────────────────────
# Section 3.1: three sub-layers — (1) masked self-attn, (2) cross-attn, (3) FFN

class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, h)
        self.cross_attn = MultiHeadAttention(d_model, h)
        self.ffn        = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayer   = nn.ModuleList([
            SublayerConnection(d_model, dropout),
            SublayerConnection(d_model, dropout),
            SublayerConnection(d_model, dropout),
        ])

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask)[0])
        x = self.sublayer[1](x, lambda x: self.cross_attn(x, memory, memory, src_mask)[0])
        x = self.sublayer[2](x, self.ffn)
        return x


# ── Encoder Stack ─────────────────────────────────────────────────────────────
# Section 3.1: N = 6 identical layers

class Encoder(nn.Module):
    def __init__(self, layer, N=6):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm   = nn.LayerNorm(layer.self_attn.d_model)