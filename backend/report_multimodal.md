# Attention Is All You Need

**Type:** Research paper (99% confidence)
**Extracted:** 7 figures, 4 tables


---

## TL;DR
The Transformer model relies entirely on attention mechanisms, eliminating recurrence and convolutions, achieving state-of-the-art results in machine translation.

---

## Summary
"Attention Is All You Need" introduces the Transformer, a novel neural network architecture that dispenses entirely with recurrence and convolutions, relying solely on attention mechanisms to draw global dependencies between input and output. This represents a significant departure from dominant sequence-to-sequence models of the time, which were based on recurrent neural networks (LSTMs/GRUs) or convolutional architectures.

The paper demonstrates that the Transformer achieves superior translation quality while being significantly more parallelizable and requiring substantially less time to train. The architecture uses multi-head self-attention and position-wise feed-forward layers in both encoder and decoder stacks.

The Transformer achieved state-of-the-art results on machine translation benchmarks, and the approach also generalized to other tasks such as English constituency parsing, demonstrating its broader applicability beyond translation.

---

## Key contributions
- Introduction of the Transformer architecture, the first sequence transduction model based entirely on self-attention, replacing recurrent and convolutional layers
- Proposal of multi-head attention, allowing the model to jointly attend to information from different representation subspaces at different positions
- Demonstrated state-of-the-art performance on WMT translation tasks (English-to-German and English-to-French), outperforming previously published models including ensembles
- Showed the architecture generalizes beyond machine translation, achieving competitive results on English constituency parsing
- Authored by researchers from Google Brain, Google Research, and the University of Toronto (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, and Kaiser)

---

## State of the art
Sequence transduction tasks (e.g., machine translation) were dominated by recurrent neural network (RNN)-based encoder-decoder architectures, often augmented with attention mechanisms. Convolutional approaches had also emerged as competitive alternatives, but both paradigms relied on sequential computation that limited parallelism and struggled with modeling long-range dependencies.

Gap: All dominant sequence transduction models relied on recurrent or convolutional layers as their core computational mechanism, limiting training parallelism and making it costly to model dependencies between distant positions. No prior work had demonstrated that attention alone—without recurrence or convolution—could serve as the sole basis for competitive sequence transduction.

**Position:** Vaswani et al. propose the Transformer, the first sequence transduction architecture built entirely on self-attention, eliminating recurrence and convolutions entirely, achieving new state-of-the-art results on WMT 2014 English-to-German and English-to-French translation while training significantly faster than recurrent or convolutional competitors.

---

## Methodology
The Transformer is the first sequence transduction model based entirely on attention mechanisms, replacing recurrent layers with stacked multi-headed self-attention and point-wise fully connected layers in an encoder-decoder architecture. It uses Scaled Dot-Product Attention and Multi-Head Attention, allowing the model to jointly attend to information from different representation subspaces. The encoder maps input sequences to continuous representations, and the decoder generates output sequences auto-regressively.

### Architecture
- Encoder-decoder structure with N = 6 identical stacked layers each
- Encoder: each layer has (1) multi-head self-attention sub-layer and (2) position-wise feed-forward sub-layer; residual connections + layer normalization around each sub-layer
- Decoder: each layer has (1) masked multi-head self-attention, (2) multi-head attention over encoder output, and (3) position-wise feed-forward sub-layer; residual connections + layer normalization around each sub-layer; masking prevents attending to future positions
- All sub-layers and embedding layers produce outputs of dimension d_model = 512
- Scaled Dot-Product Attention: computes weighted sum of values using softmax of scaled dot-product of queries and keys
- Multi-Head Attention: multiple parallel attention layers (heads) with linear projections, concatenated and projected
- Positional encodings added to input and output embeddings
- Output: linear layer followed by softmax for output probabilities
- Base model: ~0.4 seconds/step; Big model: ~1.0 seconds/step

### Datasets
- WMT 2014 English-German: ~4.5 million sentence pairs; byte-pair encoding with shared source-target vocabulary of ~37,000 tokens
- WMT 2014 English-French: 36 million sentences; 32,000 word-piece vocabulary

### Training setup
- Hardware: 1 machine with 8 NVIDIA P100 GPUs
- Optimizer: Adam with β1 = 0.9, β2 = 0.98, ε = 10⁻⁹
- Learning rate schedule: lrate = d_model^(−0.5) · min(step_num^(−0.5), step_num · warmup_steps^(−1.5)); linear warmup then inverse square root decay; warmup_steps = 4000
- Base models: 100,000 steps (~12 hours)
- Big models: 300,000 steps (~3.5 days)
- Batch size: ~25,000 source tokens and ~25,000 target tokens per batch; sentence pairs batched by approximate sequence length

### Evaluation setup
- Tasks: WMT 2014 English-to-German and English-to-French machine translation
- Primary metric: BLEU score (implied by state-of-the-art reporting on translation tasks)
- Also evaluated on English constituency parsing (Penn Treebank mentioned in references)
- Compared against previously reported models and ensembles

---

## Results
The Transformer is the first sequence transduction model based entirely on attention mechanisms, replacing recurrent and convolutional layers. It achieves a new state of the art on WMT 2014 English-to-German translation with 28.4 BLEU, outperforming all previously reported results including ensembles by over 2 BLEU. On WMT 2014 English-to-French, it achieves a new single-model state-of-the-art BLEU score of 41.8, trained in 3.5 days on eight GPUs.

### Metrics
- BLEU score: 28.4 on WMT 2014 English-to-German translation
- BLEU score: 41.8 on WMT 2014 English-to-French translation
- Training time: 3.5 days on 8 GPUs (English-to-French)

### Limitations
- Generation is still sequential (making generation less sequential is stated as a research goal)
- Not yet extended to input/output modalities beyond text (images, audio, video)
- Local/restricted attention mechanisms for efficiently handling large inputs and outputs have not yet been investigated

### Ablations
Not reported in the provided excerpts (the conclusion and reference sections are provided, but detailed ablation study results are not included in these excerpts).

---

# Replication Guide: Attention Is All You Need (Transformer)

Source: Vaswani et al., 2017 — "Attention Is All You Need" (no official replication code; original at github.com/tensorflow/tensor2tensor)

---

## Installation

```bash
pip install torch torchvision numpy matplotlib
```

---

## Core Implementation

```python
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Scaled Dot-Product Attention
# Equation: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
# ─────────────────────────────────────────────
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q : (batch, heads, seq_len, d_k)
    K : (batch, heads, seq_len, d_k)
    V : (batch, heads, seq_len, d_v)
    """
    d_k = Q.size(-1)
    # Scale: divide by sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # Fill masked positions with -inf so softmax gives ~0 weight
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output, attn_weights


# ─────────────────────────────────────────────
# Multi-Head Attention
# h = 8 heads, d_model = 512, d_k = d_v = 64
# ─────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, h=8, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.h = h
        self.d_model = d_model
        self.d_k = d_model // h   # 64
        self.d_v = d_model // h   # 64

        # Linear projections for Q, K, V and output
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)

    def split_heads(self, x):
        """(batch, seq_len, d_model) -> (batch, h, seq_len, d_k)"""
        batch_size = x.size(0)
        x = x.view(batch_size, -1, self.h, self.d_k)
        return x.transpose(1, 2)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # Project and split into h heads
        Q = self.split_heads(self.W_Q(Q))
        K = self.split_heads(self.W_K(K))
        V = self.split_heads(self.W_V(V))

        # Scaled dot-product attention across all heads in parallel
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads: (batch, h, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # Final linear projection W_O
        output = self.W_O(attn_output)
        return output, attn_weights


# ─────────────────────────────────────────────
# Position-wise Feed-Forward Network
# FFN(x) = max(0, x W1 + b1) W2 + b2
# d_model = 512, d_ff = 2048
# ─────────────────────────────────────────────
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff)
        self.W2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # max(0, x W1 + b1) is ReLU
        x = self.W2(self.dropout(F.relu(self.W1(x))))
        return x


# ─────────────────────────────────────────────
# Positional Encoding
# PE(pos,2i)   = sin(pos / 10000^(2i/d_model))
# PE(pos,2i+1) = cos(pos / 10000^(2i/d_model))
# ─────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)   # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────
# Single Encoder Layer
# LayerNorm(x + Sublayer(x))
# ─────────────────────────────────────────────
class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, x, src_mask=None):
        # Sub-layer 1: multi-head self-attention + residual + LayerNorm
        attn_output, _ = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # Sub-layer 2: position-wise FFN + residual + LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        return x


# ─────────────────────────────────────────────
# Encoder: N = 6 identical layers
# ─────────────────────────────────────────────
class Encoder(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, N=6, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, src_mask=None):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


# ─────────────────────────────────────────────
# Single Decoder Layer
# Three sub-layers:
#   1. Masked multi-head self-attention
#   2. Multi-head cross-attention over encoder output
#   3. Position-wise FFN
# ─────────────────────────────────────────────
class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, h, dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn        = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # Sub-layer 1: masked self-attention
        attn1, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(attn1))

        # Sub-layer 2: cross-attention (Q from decoder, K/V from encoder)
        attn2, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout2(attn2))

        # Sub-layer 3: position-wise FFN
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_output))
        return x


# ─────────────────────────────────────────────
# Decoder: N = 6 identical layers
# ─────────────────────────────────────────────
class Decoder(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, N=6, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return self.norm(x)


# ─────────────────────────────────────────────
# Full Transformer (base model)
# d_model=512, h=8, N=6, d_ff=2048, P_drop=0.1
# ─────────────────────────────────────────────
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        h=8,
        N=6,
        d_ff=2048,
        dropout=0.1,
        max_len=5000,
    ):
        super().__init__()
        self.d_model = d_model

        # Embedding layers (shared weight option not applied here for clarity)
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        self.pos_encoding = PositionalEncoding(d_model, dropout, max_len)

        self.encoder = Encoder(d_model, h, d_ff, N, dropout)
        self.decoder = Decoder(d_model, h, d_ff, N, dropout)

        # Final linear + softmax projection to vocabulary
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask=None):
        # Scale embeddings by sqrt(d_model) as per the paper
        src_emb = self.src_embedding(src) * math.sqrt(self.d_model)
        src_emb = self.pos_encoding(src_emb)
        enc_output = self.encoder(src_emb, src_mask)
        return enc_output

    def decode(self, tgt, enc_output, src_mask=None, tgt_mask=None):
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model