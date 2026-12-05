+++
date        = '2026-12-03T09:00:00+05:30'
draft       = true
title       = 'The mathematics of an LLM forward pass'
description = '_Every formula needed to take a decoder-only transformer from hidden state to logits_'
tags        = ["machine-learning", "transformers", "linear-algebra"]
project     = 'notes-from-the-underground'
+++

A reference sheet for the operations inside one forward pass of a decoder-only transformer, in the
order they run. The concrete numbers are those of qwen2.5-0.5B (see
[Understanding qwen2.5-0.5B](/writing/qwen_c_part_3/)), but the formulae are the same for any
model in the Llama/Qwen family.

| Symbol | Meaning | qwen2.5-0.5B |
|---|---|---|
| $d$ | hidden size | 896 |
| $n_h$ | query heads | 14 |
| $n_{kv}$ | key/value heads | 2 |
| $d_h$ | head dimension | 64 |
| $d_{ff}$ | MLP intermediate size | 4864 |
| $V$ | vocabulary size | 151936 |
| $\theta$ | RoPE base | $10^6$ |
| $\varepsilon$ | RMSNorm epsilon | $10^{-6}$ |
| $p$ | position of the current token | |

## RMSNorm

Each block normalises its input before attention and again before the MLP. RMSNorm divides by the
root-mean-square of the vector (no mean subtraction, unlike LayerNorm) and then scales each
component by a learned weight $w_i$:

$$
y_i = \frac{x_i}{\sqrt{\dfrac{1}{d}\displaystyle\sum_{j=1}^{d} x_j^2 + \varepsilon}} \cdot w_i,
\qquad d = 896,\;\; \varepsilon = 10^{-6}
$$

$\varepsilon$ keeps the denominator away from zero.

## Q, K, V projections

The normalised hidden state $h$ is projected into queries, keys and values. Qwen2.5 keeps a bias on
these three projections (and nowhere else):

$$
\begin{aligned}
q &= W_q\, h + b_q &&\in \mathbb{R}^{896} \;(14 \times 64) \\
k &= W_k\, h + b_k &&\in \mathbb{R}^{128} \;(2 \times 64) \\
v &= W_v\, h + b_v &&\in \mathbb{R}^{128} \;(2 \times 64)
\end{aligned}
$$

$q$ is read as $n_h = 14$ heads of $d_h = 64$; $k$ and $v$ as $n_{kv} = 2$ heads of 64.

## [Rotary positional embeddings (RoPE)](https://gradientupdate.substack.com/p/implementing-the-modern-llm-stack?utm_campaign=post-expanded-share&utm_medium=web&triedRedirect=true)
Attention computes $\mathrm{score} = q \dot k$ for every pair of tokens, and that dot product has no idea where either token sits. The scores are identical no matter the ordering of tokesn within the sequence. This is a fundamental flaw, as the positions of the tokens are ignored completely and the relative distance among tokes does not matter. The LLM needs a way to encode ordering of tokens within the sequence.

**What RoPE does:** RoPE rotates the $\vec{q}$ and $\vec{k}$ vectors by an angle that depends on the tokens position. It splits the 64 dimension head vector into 32 pairs and treats each pair as a point in 2D space. In a given pair $i$, the point at position $m$ is rotated by an angle $m \cdot \omega_i = \theta^{\frac{-2i}{64}}; \qquad \theta = 10^6$ 

The key property is that a rotation by $m_{\alpha}$ dotted iwth a rotation by $n_{\alpha}$ depends only on the gap $m - n$. This means that $q_{m} \cdot k_{n}$ carries **relative** position for free, despite each vector being rotated by its own absolute position. The 32 frequencies range from fast to slow. **Some pairs resolve nearby tokens and others track long range distance**. 









































### Frequencies

Each of the $d_h/2 = 32$ pairs gets its own frequency, falling geometrically from 1 down to nearly
$1/\theta$:

$$
\omega_i = \theta^{-2i/64}, \qquad \phi_i = p \cdot \omega_i, \qquad i = 0, \dots, 31, \quad \theta = 10^6
$$

### Rotation

Qwen uses the "half-split" pairing: component $i$ is paired with component $i + 32$ (rather than
with its neighbour $i+1$). Each pair is rotated by $\phi_i$:

$$
\begin{aligned}
x'_i &= x_i \cos\phi_i - x_{i+32} \sin\phi_i \\
x'_{i+32} &= x_{i+32} \cos\phi_i + x_i \sin\phi_i
\end{aligned}
$$

which is just a 2D rotation matrix applied to each pair:

$$
\begin{pmatrix} x'_i \\ x'_{i+32} \end{pmatrix}
=
\begin{pmatrix} \cos\phi_i & -\sin\phi_i \\ \sin\phi_i & \cos\phi_i \end{pmatrix}
\begin{pmatrix} x_i \\ x_{i+32} \end{pmatrix}
$$

This is applied to every query head and every key head, but not to $v$. Because rotations compose,
the dot product of a query rotated by position $p$ with a key rotated by position $t$ depends only
on $p - t$ — that is what makes the encoding *relative*.

## Grouped-query attention (GQA)

There are 14 query heads but only 2 key/value heads, so each K/V head is shared by a group of
$n_h / n_{kv} = 7$ query heads:

$$
\text{kv\_head}(h) = \left\lfloor \frac{h}{7} \right\rfloor, \qquad h = 0, \dots, 13
$$

Heads 0–6 read K/V head 0; heads 7–13 read K/V head 1. This shrinks the KV cache by a factor of 7
compared with full multi-head attention.

## Attention scores and softmax

For query head $h$ in group $g = \text{kv\_head}(h)$, the score against each cached position $t$
is the scaled dot product

$$
s_t = \frac{q^{(h)} \cdot k_t^{(g)}}{\sqrt{d_h}}, \qquad t = 0, \dots, p
$$

Causality is automatic during decoding: only positions $0 \dots p$ exist in the cache. The scores
are turned into weights with a numerically stable softmax, subtracting the maximum before
exponentiating so that no $e^{s}$ overflows:

$$
a_t = \frac{e^{\,s_t - m}}{\displaystyle\sum_{\tau=0}^{p} e^{\,s_\tau - m}}, \qquad m = \max_{\tau} s_\tau
$$

Subtracting $m$ doesn't change the result, since it multiplies numerator and denominator by the same
$e^{-m}$.

## Attention output

Each head's output is the attention-weighted sum of the values in its group:

$$
o^{(h)} = \sum_{t=0}^{p} a_t \, v_t^{(g)} \;\in \mathbb{R}^{64}
$$

The 14 head outputs are concatenated into $o \in \mathbb{R}^{896}$.

## Output projection and residual

The concatenated heads are mixed by $W_o$ (no bias) and added back onto the residual stream:

$$
x \leftarrow x + W_o\, o
$$

## SwiGLU MLP

After a second RMSNorm, $h$ goes through a gated MLP. Two parallel projections up to
$d_{ff} = 4864$: one passed through SiLU acts as a gate on the other, and the product is projected
back down and added to the residual:

$$
\begin{aligned}
g &= W_{\text{gate}}\, h &&\in \mathbb{R}^{4864} \\
u &= W_{\text{up}}\, h &&\in \mathbb{R}^{4864} \\
\mathrm{SiLU}(z) &= \frac{z}{1 + e^{-z}} \\
a &= \mathrm{SiLU}(g) \odot u \\
x &\leftarrow x + W_{\text{down}}\, a &&\in \mathbb{R}^{896}
\end{aligned}
$$

$\odot$ is element-wise multiplication.

## Final norm and LM head

After the last of the 24 blocks, the residual stream gets one more RMSNorm with its own weights, and
is projected onto the vocabulary. qwen2.5-0.5B ties this projection to the token embedding matrix
$E \in \mathbb{R}^{V \times d}$:

$$
\begin{aligned}
\hat{x} &= \mathrm{RMSNorm}(x,\; w_{\text{final}}) \\
\text{logits} &= E\, \hat{x} \;\in \mathbb{R}^{151936}
\end{aligned}
$$

A softmax over the logits (usually after temperature scaling) gives the next-token distribution.
