# Srinivas Reddy Pittu (700777009)

# Transformer_Attention-and-Encoder_Block

This repository contains coding solutions for **Home Assignment 5 – Part B** of CS5710 Machine Learning.  
It focuses on key components of the **Transformer architecture**, including:

- Scaled dot-product attention implemented with **NumPy**
- A simplified Transformer encoder block implemented with **PyTorch**

---

## 🚀 ML Coding Tasks – Part B

### 📌 Task Overview

---

## 🔹 Q1 – Scaled Dot-Product Attention (NumPy)

### Implements:

- Query–Key similarity using matrix multiplication  
- Scaling by \( \sqrt{d_k} \)  
- Softmax normalization over keys  
- Weighted sum of value vectors to generate context  
- Uses the standard attention formula:

  \[
  \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
  \]

### Goal

Compute the **attention weights** and **context vectors** that form the core of self-attention in Transformer models.

### Key Features

- Fully implemented using **NumPy**  
- Stable softmax implementation (with max-shift)  
- Input and output shapes consistent with Transformer attention  
- Directly follows the attention mechanism taught in class  

---

## 🔹 Q2 – Simple Transformer Encoder Block (PyTorch)

### Implements:

- **Multi-Head Self-Attention**
  - Uses `nn.MultiheadAttention` with `batch_first=True`
  - Self-attention: Q = K = V = input embeddings
- **Feed-Forward Network (FFN)**
  - Two linear layers with ReLU activation
  - Expands to a higher dimension and projects back
- **Add & Norm Layers**
  - Residual connections after attention and FFN
  - `nn.LayerNorm` for stable training

### Model Configuration

- Model dimension: **d_model = 128**  
- Number of heads: **h = 8**  
- Feed-forward hidden dimension: **ff_dim = 256**  
- Preserves input shape: (batch_size, seq_len, d_model)

### Goal

Build a minimal but functional **Transformer encoder block** that combines:

- Multi-head self-attention  
- Position-wise feed-forward network  
- Residual connections and layer normalization  

to show how a full encoder layer works in practice.

---

## 📐 Shape Verification (Requirement)

Input batch:

- Batch size: **32**  
- Sequence length: **10** tokens  
- Embedding size: **128**

Output shape from the encoder block:

```text
torch.Size([32, 10, 128])
