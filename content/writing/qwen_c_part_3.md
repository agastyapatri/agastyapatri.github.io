+++
date        = '2026-12-01T10:30:00+05:30'
draft       = true
title       = "Understanding qwen2.5-0.5B"
description = "_Notes on the model architecture, forward pass and mathematics_"
tags        = ["machine-learning", "llm-inference", "transformers", "linear-algebra"]
project     = 'qwen-c'

# Formulae from §2.1 onwards, reusable anywhere in this post as $$\name$$ (or inline $\name$).
macros = [
  ['\rmsnorm', '''
\mathrm{RMSNorm}:
y_i = \frac{x_i}{\sqrt{\dfrac{1}{d}\displaystyle\sum_{j=1}^{d} x_j^2 + \varepsilon}} \cdot w_i, \qquad d = 896,\;\; \varepsilon = 10^{-6}
'''],
  ['\qkvproj', '''
\begin{aligned}
q &= W_q\, h + b_q &&\in \mathbb{R}^{896} \;(14 \times 64) \\
k &= W_k\, h + b_k &&\in \mathbb{R}^{128} \;(2 \times 64) \\
v &= W_v\, h + b_v &&\in \mathbb{R}^{128} \;(2 \times 64)
\end{aligned}
'''],
  ['\ropefreqs', '''
\omega_i = \theta^{-2i/64}, \qquad \phi_i = p \cdot \omega_i, \qquad i = 0, \dots, 31, \quad \theta = 10^6
'''],
  ['\roperotation', '''
\begin{aligned}
x'_i &= x_i \cos\phi_i - x_{i+32} \sin\phi_i \\
x'_{i+32} &= x_{i+32} \cos\phi_i + x_i \sin\phi_i
\end{aligned}
'''],
  ['\ropematrix', '''
\begin{pmatrix} x'_i \\ x'_{i+32} \end{pmatrix}
=
\begin{pmatrix} \cos\phi_i & -\sin\phi_i \\ \sin\phi_i & \cos\phi_i \end{pmatrix}
\begin{pmatrix} x_i \\ x_{i+32} \end{pmatrix}
'''],
  ['\gqaheadmap', '''
\text{kv\_head}(h) = \left\lfloor \frac{h}{7} \right\rfloor, \qquad h = 0, \dots, 13
'''],
  ['\softmax', '''
a_t = \frac{e^{\,s_t - m}}{\displaystyle\sum_{\tau=0}^{p} e^{\,s_\tau - m}}, \qquad m = \max_{\tau} s_\tau
'''],
  ['\attnout', '''
o^{(h)} = \sum_{t=0}^{p} a_t \, v_t^{(g)} \;\in \mathbb{R}^{64}
'''],
  ['\outproj', '''
x \leftarrow x + W_o\, o
'''],
  ['\swiglu', '''
\begin{aligned}
g &= W_{\text{gate}}\, h &&\in \mathbb{R}^{4864} \\
u &= W_{\text{up}}\, h &&\in \mathbb{R}^{4864} \\
\mathrm{SiLU}(z) &= \frac{z}{1 + e^{-z}} \\
a &= \mathrm{SiLU}(g) \odot u \\
x &\leftarrow x + W_{\text{down}}\, a &&\in \mathbb{R}^{896}
\end{aligned}
'''],
  ['\lmhead', '''
\hat{x} = \mathrm{RMSNorm}(x,\; w_{\text{final}}) \\
\\
\text{logits} = E\, \hat{x} \;\in \mathbb{R}^{151936}
'''],
]
+++
##  Introduction
For [`qwen.c`](https://github.com/agastyapatri/qwen.c), I'm targeting the 0.5B variant of the [qwen-2.5](https://qwen.ai/blog?id=qwen2.5-llm)
LLM. This post is an elucidation of the actual structure and data-flow of the model from the input of token ids to the output logits. The tokenization discussion will be treated differently.

Every formula here is also collected in [The mathematics of an LLM forward pass](/writing/underground_llm_math/), and the notation is defined in the [glossary of mathematics](/writing/underground_6_ml_glossary/).

To start with, here is a breakdown of the model's architectural parameters which dicate the final paramter count:  

| Parameter                    | Symbol        | Value     |
| :--------------------------- | :------------ | --------: |
| Vocabulary size              | $V$           | 151936    |
| Hidden dimension             | $d$           | 896       |
| Decoder layers               | $L$           | 24        |
| Query heads                  | $n_q$         | 14        |
| Key/value heads ([GQA](/writing/underground_understanding_gqa/)) | $n_{kv}$      | 2         |
| Head dimension               | $d_h$         | 64        |
| MLP intermediate size        | $d_{ff}$      | 4864      |
| MLP activation               |               | SwiGLU    |
| RoPE base                    | $\theta$      | $10^{6}$  |
| RMSNorm epsilon              | $\varepsilon$ | $10^{-6}$ |
| Context length               |               | 32768     |
| Tied input/output embeddings |               | yes       |
| **Total parameters**         |               | **0.49B** |

The model's forward pass can be broken into three stages that every input sequence of tokens has to be put through: 
1. A **Token Embedding** lookup which converts an integer vector of tokens into a set of vectors in the embedding space of the model.
2. A set of **Decoder Layers**, which sequentially process and refine token representations.
3. A **Language Modelling** head which projects the final hidden state into raw prediction scores (logits) across the entire vocabulary, determining the next token in the sequence.

![Sketch of the qwen.c project structure](/diagrams/qwen_forward_pass(2).svg)


Lets dive into these stages step-by-step:

## 1. Token Embedding
An embedding is a vector representation of a token; a projection of an integer token onto the high-dimensional embedding space of the LLM. These vector representations are learned during pre-training.
Qwen2.5-0.5B contains a token embedding table $E \in \mathbb{R}^{V \times d}$, which maps each token in the model's vocabulary to a vector in it's embedding space: 
$$
x = E[\,t\,], \qquad E \in \mathbb{R}^{151936 \times 896}
$$


This operation is a row copy from $E$. A sequence of $T$ tokens is transformed into a $[T, 896]$ matrix. For instance, for a sequence of 5 tokens $[0, 1, 2, 3, 4]$: 

$$
\underset{1 \times 5}{[0, 1, 2, 3, 4]} \rightarrow
\underset{5 \times 896}{\begin{bmatrix}
E_{0,0} & E_{0,1} & \cdots & E_{0,895} \\
E_{1,0} & E_{1,1} & \cdots & E_{1,895} \\
\vdots & \vdots & \ddots & \vdots \\
E_{4,0} & E_{4,1} & \cdots & E_{4,895}
\end{bmatrix}}
$$

## 2. Decoder Layers
Qwen2.5-0.5B uses a stack of 24-layer causal decoder only transformers. Each of the 24 blocks are identical, and they process tokens sequentially through two main sub-layers with residual connections. The hidden state throughout remains $d = 896$. 

It is helpful to think of the incoming $x$ to be a shared workspace that runs through all of the 24 layers. Each layer reads from it **pre-norm** , computes something, and adds back to it before passing it on to the next layer.

Each decoder block does:
$$
\begin{aligned}
h &= \mathrm{RMSNorm}(x,\; w_{\text{in}}) \\
x &\leftarrow x + \mathrm{Attention}(h) \\
h &= \mathrm{RMSNorm}(x,\; w_{\text{post}}) \\
x &\leftarrow x + \mathrm{MLP}(h)
\end{aligned}
$$
Schematically:
![Sketch of the qwen.c project structure](/diagrams/qwen_decoder_layer.svg)

Let's understand exactly what happens in each of the decoder layers, step by step. Consider the embedding of a single token: a vector $x \in \mathbb{R}^{896}$. 

### Step 1: $\mathrm{RMSNorm}$, pre-attention
Each decoder block calculates a norm of the incoming vector:
$$
h = \mathrm{RMSNorm}(x, w_{in}); \qquad h \in \mathbb{R}^{896}
$$
RMSNorm re-scales the input vector to a unit Root Mean Square, ensuring that every projection can be trained on a consistent scale. The learned weight $w_{in}$ can apply a per-channel gain.
This normalized copy of $x$ goes into the attention sublayer: $\mathrm{Attention}(h)$ 
### Step 2: $Q$, $K$, $V$ Projections
$$
\qkvproj
$$

### Step 3: $\mathrm{RoPE}$ on $q$ and $k$
### Step 4: Write $k$ and $v$ into the KV Cache 
### Step 5: Attention scores per query head 
### Step 6: Softmax 
### Step 7: Weighted sum of values 
### Step 8: Concatentate heads and output projections 
### Step 9: Residual add 
### Step 10: $\mathrm{RMSNorm}$ again, post attention
### Step 11: $\mathrm{SwiGLU}$ MLP
### Step 12: Residual Add


##  3.  Language Modelling Head

