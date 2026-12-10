+++
date        = '2026-12-06T12:00:00+05:30'
draft       = false
title       = "Understanding `Qwen2.5-0.5B`"
description = "_Notes on the model architecture, forward pass and mathematics_"
tags        = ["machine-learning", "llm-inference", "transformers", "linear-algebra"]
project     = 'qwen-c'
part        = 2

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
\qquad \text{logits} = E\, \hat{x} \;\in \mathbb{R}^{151936}
'''],
]
+++
##  Introduction
For the [`qwen.c`](https://github.com/agastyapatri/qwen.c) inference engine, I'm targeting the 0.5B variant of the [qwen-2.5](https://qwen.ai/blog?id=qwen2.5-llm)
LLM. 

<!-- Every formula here is also collected in [The mathematics of an LLM forward pass](/writing/underground_llm_math/), and the notation is defined in the [glossary of mathematics](/writing/underground_6_ml_glossary/). -->

[`Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) is a causal language model which features 24 decoder transformer blocks, each with `RoPE`, `SwiGLU`, pre-attention and pre-MLP `RMSNorm`, `GQA` and bias in the attention `QKV`. 
This post is an elucidation of the actual structure and data-flow of the model from the input of token ids to the output logits. I do not cover tokenization here; that discussion will be treated differently.


To start with, here is a breakdown of the model's architectural parameters, some of which dictate the final parameter count:  

| Parameter                    | Symbol        | Value     |
| :--------------------------- | :------------ | --------: |
| Vocabulary size              | $V$           | 151936    |
| Hidden dimension             | $d$           | 896       |
| Decoder layers               | $L$           | 24        |
| Query heads                  | $n_q$         | 14        |
| Key/value heads              | $n_{kv}$      | 2         |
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


Let's dive into these stages step-by-step:

## 1. Token Embedding
An embedding is a vector representation of a token. `Qwen2.5-0.5B` ships with a table of vector embeddings $E \in \mathbb{R}^{V \times d}$, with each row corresponding to a token ID in the model's vocabulary. These vector representations are learned during pre-training.
$$
x = E[\,t\,], \qquad E \in \mathbb{R}^{151936 \times 896}
$$

The $\mathrm{token\_id} \rightarrow \mathrm{vector\_embedding}$ operation is a simple row copy from $E$. A sequence of $T$ tokens is transformed into a $[T, 896]$ matrix. For instance, for a sequence of 5 tokens $[0, 1, 2, 3, 4]$: 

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
`Qwen2.5-0.5B` uses a stack of 24 causal decoder only transformer blocks. The 24 blocks are identical in structure, and they process tokens sequentially through two main sub-layers with residual connections. The hidden state throughout remains $d = 896$. 

It is helpful to think of the incoming $x$ to be a shared workspace that runs through all of the 24 layers; a residual stream. Each layer reads from it **pre-norm** , computes, and adds back to it before passing it on to the next layer.

The decoder transformer block itself can be broken down into its **Attention** and **FFN / MLP** sublayers. Each sublayer reads a normalized copy of the output of the residual stream and adds its own output.
-   **The Attention Sublayer** uses Grouped-Query Attention ([`GQA`](https://sebastianraschka.com/llm-architecture-gallery/gqa/)) as opposed to the standard Multi-Head Attention ([`MHA`](https://sebastianraschka.com/llm-architecture-gallery/mha/)). Each attention sublayer uses 14 query heads and 2 key-value heads, meaning that each KV head is shared across a group of 7 query heads, cutting memory use by the KV cache by a factor of 7 during inference.

-   **The MLP sublayer** processes each position within a sequence independently with the same weights. The residual stream, which now includes the output of the attention sublayer is normalized yet again, transformed by the **Swish-Gated Linear Unit** (`SwiGLU`) activation and finally added to the residual stream.

Here's what happens within each decoder block:
$$
\begin{aligned}
h &= \mathrm{RMSNorm}(x,\; w_{\text{in}}) \\
x &\leftarrow x + \mathrm{Attention}(h) \\
h &= \mathrm{RMSNorm}(x,\; w_{\text{post}}) \\
x &\leftarrow x + \mathrm{MLP}(h)
\end{aligned}
$$
$x$ is the output from the previous decoder block; the **residual stream**. 

Schematically:
![Sketch of the qwen.c project structure](/diagrams/qwen_decoder_layer.svg)

Stacking each of these blocks lets the model alternate between gathering context from other tokens and transforming what it has gathered. Let's understand exactly what happens in each of the decoder layers, step by step. Consider the embedding of a single token: a vector $x \in \mathbb{R}^{896}$ which corresponds to the token at position $p$ in an input sequence. 

### Step 1: $\mathrm{RMSNorm}$, pre-attention
Every layer adds something to the residual stream, so left alone its magnitude would drift from layer to layer, and the projections downstream would see inputs on wildly different scales. So before attention touches $x$, each block normalises a copy of it:
$$
\rmsnorm
$$
$$
h = \mathrm{RMSNorm}(x, w_{\text{in}}), \qquad h \in \mathbb{R}^{896}
$$
RMSNorm rescales the vector to unit root-mean-square, and the learned weight $w_{\text{in}}$ then applies a per-channel gain. Note that $x$ itself is left untouched; only $h$ goes into attention.

### Step 2: $Q$, $K$, $V$ projections
Attention needs three different views of each token: a *query* for what it is looking for, a *key* for what it can be matched on, and a *value* for what it hands over if it is matched. These are just three linear projections of $h$. One Qwen quirk: unlike most modern LLMs, these projections carry a bias.
$$
\qkvproj
$$
This is where GQA first shows up. $k$ and $v$ are 7× smaller than $q$, because the 14 query heads share just 2 key/value heads between them.

### Step 3: $\mathrm{RoPE}$ on $q$ and $k$
Attention alone has no notion of ordering. In the absence of positional information, “dog bites man” and “man bites dog” look identical to the model. This problem is solved by rotating $q$ and $k$ (not $v$) by an angle which is dependent on the token’s position $p$.

Each 64-dim head is split into 32 pairs of dimensions, $(i, i+32)$, and each pair gets its own frequency:
$$
\ropefreqs
$$
Each pair is then treated as a point in a plane and rotated by $\phi_i$:
$$
\ropematrix
$$
The dot product depends on the angle between two vectors as well as their magnitudes. So, if $q$ is rotated by $p\,\omega_i$ and $k$ by $t\,\omega_i$, the positional information cancels out (because the vector has been purely rotated), and the score $q_p \cdot k_t$ is determined by the contents of the vectors and the distance between them $p - t$, but not by $p$ or $t$ individually.

In `qwen.c` the rotation is applied in place to every head of a vector at once, with $n_h = 14$ for $q$ and $n_h = 2$ for $k$:
$$
\small
\begin{array}{rl}
\hline
& \textbf{Algorithm 1: } \mathrm{RoPE}(x,\, d,\, n_h,\, \theta,\, p) \\
\hline
& \textbf{Input: } x \in \mathbb{R}^{d} \text{ holding } n_h \text{ heads},\; \text{base } \theta,\; \text{position } p \\
& \textbf{Output: } x, \text{ rotated in place} \\[4pt]
1: & d_h \leftarrow d / n_h, \quad n \leftarrow d_h / 2 \\
2: & \textbf{for } i = 0 \textbf{ to } n_h - 1 \textbf{ do} \\
3: & \quad \textbf{for } j = 0 \textbf{ to } n - 1 \textbf{ do} \\
4: & \qquad \phi \leftarrow p \cdot \theta^{-2j / d_h} \\
5: & \qquad a \leftarrow x[\,i\,d_h + j\,], \quad b \leftarrow x[\,i\,d_h + j + n\,] \\
6: & \qquad x[\,i\,d_h + j\,] \leftarrow a\cos\phi - b\sin\phi \\
7: & \qquad x[\,i\,d_h + j + n\,] \leftarrow a\sin\phi + b\cos\phi \\
8: & \quad \textbf{end for} \\
9: & \textbf{end for} \\
\hline
\end{array}
$$

### Step 4: Writing $k$ and $v$ into the KV cache
Once a token's key and value are computed, they never change. So instead of recomputing them for the whole prefix every time we generate a token, we store the $v$ and the post-RoPE $k$ at row $p$ of each layer's cache, and later tokens simply read them back. This makes each new token $O(p)$ attention work, instead of re-running all $p$ previous tokens through the stack.

The cost is $24 \times 2 \times 128$ floats per token, i.e. 24 KiB in fp32. Without GQA it would be 7× that.

### Step 5: Attention scores
Now the current token gets to ask how relevant each earlier token is to it. Each of the 14 query heads reads from the KV head its group shares:
$$
\gqaheadmap
$$
and scores itself against every cached position up to and including its own:
$$
s_t = \frac{q^{(h)} \cdot k_t^{(g)}}{\sqrt{64}}, \qquad t = 0, \dots, p
$$
Stopping at $p$ *is* the causal mask here: while decoding, future tokens simply haven't been generated yet. (During prefill, when the whole prompt is processed at once, they have to be masked out explicitly.) The $1/\sqrt{d_h}$ keeps the scores from growing with the head dimension.

For all 14 heads at once, with the scores stored row by row in a buffer $S$ of $n_h \times T_{\max}$ floats:
$$
\small
\begin{array}{rl}
\hline
& \textbf{Algorithm 2: } \mathrm{AttentionScores}(q,\, K,\, n_h,\, n_{kv},\, d_h,\, p) \\
\hline
& \textbf{Input: } q \in \mathbb{R}^{n_h d_h},\; \text{key cache } K \text{ with rows } k_0, \dots, k_p \in \mathbb{R}^{n_{kv} d_h},\; \text{position } p \\
& \textbf{Output: } \text{scores } S[\,h\,][\,t\,] \text{ for every head } h \text{ and position } t \le p \\[4pt]
1: & r \leftarrow n_h / n_{kv}, \quad c \leftarrow 1 / \sqrt{d_h} \\
2: & \textbf{for } h = 0 \textbf{ to } n_h - 1 \textbf{ do} \\
3: & \quad g \leftarrow \lfloor h / r \rfloor \\
4: & \quad \textbf{for } t = 0 \textbf{ to } p \textbf{ do} \\
5: & \qquad s \leftarrow 0 \\
6: & \qquad \textbf{for } j = 0 \textbf{ to } d_h - 1 \textbf{ do} \\
7: & \qquad\quad s \leftarrow s + q[\,h\,d_h + j\,] \cdot k_t[\,g\,d_h + j\,] \\
8: & \qquad \textbf{end for} \\
9: & \qquad S[\,h\,][\,t\,] \leftarrow c \cdot s \\
10: & \quad \textbf{end for} \\
11: & \textbf{end for} \\
\hline
\end{array}
$$

### Step 6: Softmax
The raw scores can be any size, so we turn them into non-negative weights that sum to 1:
$$
s^{(h)}_{t} = \frac{q^{(h)}_{p} \cdot k^{(g)}_{t}}{\sqrt{64}}, \qquad g = \left\lfloor \frac{h}{7} \right\rfloor,\quad t = 0, \dots, p
$$
Subtracting the max $m$ cancels out between the numerator and the denominator, so the result is unchanged. In practice it stops `expf` from overflowing on large scores.

-   $s^{(h)}_t$ is the score of head $h$ against position $t$.
-   $q^{(h)}_p$ is head $h$'s query for the current token at position $p$.
-   $k^{(g)}_t$ is the cached key at position $t$ from the KV head that h's group shares.

### Step 7: Weighted sum of values
This is the step where information actually moves between tokens. Each head's output is the average of the cached values, weighted by how much attention it paid to each position:
$$
\attnout
$$

### Step 8: Concatenating heads and the output projection
Each head has attended independently, so the 14 outputs are laid end to end into $o = [\,o^{(0)}; \dots; o^{(13)}\,] \in \mathbb{R}^{896}$ and mixed by $W_o \in \mathbb{R}^{896 \times 896}$ (no bias this time), letting the model combine what the different heads found. In memory, the "concatenation" costs nothing: each head just writes into its own 64-float slice of $o$.

Since $o$ already holds the heads side by side, the only real work is a matrix-vector product:
$$
\small
\begin{array}{rl}
\hline
& \textbf{Algorithm 3: } \mathrm{OutputProjection}(o,\, W_o,\, d) \\
\hline
& \textbf{Input: } o \in \mathbb{R}^{d} \text{ with head } h \text{ in } o[\,h\,d_h : (h+1)\,d_h\,],\; W_o \in \mathbb{R}^{d \times d} \\
& \textbf{Output: } y = W_o\, o \in \mathbb{R}^{d} \\[4pt]
1: & \textbf{for } i = 0 \textbf{ to } d - 1 \textbf{ do} \\
2: & \quad s \leftarrow 0 \\
3: & \quad \textbf{for } j = 0 \textbf{ to } d - 1 \textbf{ do} \\
4: & \qquad s \leftarrow s + W_o[\,i\,][\,j\,] \cdot o[\,j\,] \\
5: & \quad \textbf{end for} \\
6: & \quad y[\,i\,] \leftarrow s \\
7: & \textbf{end for} \\
\hline
\end{array}
$$
Every output channel $y_i$ reads from all 896 entries of $o$, i.e. from every head: this is the mixing.

### Step 9: Residual add
The result is *added* back into the stream, not swapped in:
$$
\outproj
$$
This way $x$ keeps everything it already knew, and during training gradients get a direct path through all 24 layers.

### Step 10: $\mathrm{RMSNorm}$ again, pre-MLP
For the same reason as in Step 1, the MLP should see an input on a consistent scale, however much attention just added. So $x$ is normalised again, this time with its own weight:
$$
h = \mathrm{RMSNorm}(x, w_{\text{post}})
$$

### Step 11: $\mathrm{SwiGLU}$ MLP
Attention mixed information *across* tokens. The MLP now works on each token on its own, and it is where most of the model's knowledge lives: its three matrices hold about 13M of the roughly 15M parameters in each layer.

It expands $h$ to $d_{ff} = 4864$ dimensions twice, once into a gate $g$ and once into $u$. The gate decides how much of each channel of $u$ gets through:
$$
\begin{aligned}
g &= W_{\text{gate}}\, h, \qquad u = W_{\text{up}}\, h \\
a &= \mathrm{SiLU}(g) \odot u, \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}}
\end{aligned}
$$

### Step 12: Residual add
Finally, $a$ is projected back down to 896 dimensions and added to the stream, just as in Step 9:
$$
x \leftarrow x + W_{\text{down}}\, a
$$
This $x$ becomes the input to the next layer. After layer 24, it goes to the LM head.

----------
##  3.  Language Modelling Head
The final hidden state is normalised one last time and projected onto the vocabulary. Since the embeddings are tied, the output matrix is $E$ itself, saving $151936 \times 896 \approx 136$M parameters (over a quarter of the model):
$$
\lmhead
$$
The output of this operation is a $151936$ dim vector, and each logit in this vector is a dot product between $\hat{x}$ and a token's embedding: **the larger the dot product, the more likely**. It is important to note that the logits themselves are **deterministic**: identical inputs on a fixed implementation / hardware with identical context will give the same output.

A softmax over the logits turns these raw, unnormalized scores into next-token probabilities, and sampling strategies with temperature and other parameters yield the next token, completing the autoregressive loop.
