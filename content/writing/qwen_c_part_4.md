+++
date = '2026-12-18T18:26:38+05:30'
draft = false
title = "How do next-token predictors determine the next token?"
description = 'Understanding token sampling and autoregressive decoding in LLMs for the [`qwen.c`](https://github.com/agastyapatri/qwen.c) inference engine'
tags = ["llms"]
project     = 'qwen-c'
part        = 4
+++
In an LLM, like any other neural network, the [forward pass](https://agastyapatri.com/writing/qwen_c_part_2) really only just computes a single output. In this case they are the logits: raw scores assigned to each token in the model's vocabulary. For Qwen2.5-0.5B, this results in a vector of $[151936]$ unnormalized floats. Token generation is a step beyond this: a process by which the model is able to iteratively generate a series of tokens which follow, plausibly, the ones that came before.

This process is broadly known as **autoregressive decoding**. In this post, I explore just that: what the decode process really is, how the next token is selected, and what common parameters affect the determination of the next token.


##  Interpreting logits
The last thing the model does in a forward pass is take the final hidden state $\hat{x}$ and compute its [dot product](https://agastyapatri.com/writing/qwen_c_part_2/#3--language-modelling-head) with the embedding of every token in the vocabulary:
$$
z = E\,\hat{x} \;\in \mathbb{R}^{151936}, \qquad z_i = E_i \cdot \hat{x}
$$
Logits are not probabilities. They are a score of how well a particular token would follow given everything the model has seen thus far. A token with a higher logit is a stronger candidate to be chosen next. What matters, really, is the difference between two logits.

Consider a prompt "Hello", which corresponds to a single token in the Qwen2.5-0.5B vocabulary. The output logits of the first 101 tokens look something like:

```tikz {packages="pgfplots"}
% alt: Stem plot of the raw logits of token ids 0 to 100 after the prompt Hello. Token 11, the comma, is the highest at 15.03.
% caption: Raw logits for token ids 0 to 100, after a forward pass on the prompt "Hello".
\begin{tikzpicture}
\begin{axis}[
  width=13.5cm, height=6.5cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=-7, ymax=18, xtick={0,10,...,100},
  xlabel={token id}, ylabel={logit $z_i$}, clip=false
]
\draw[thin] (axis cs:-1,0) -- (axis cs:101,0);
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,14.12) (1,6.99) (2,4.20) (3,5.42) (4,2.76) (5,7.24) (6,4.72) (7,5.97) (8,5.82) (9,4.23)
    (10,5.79) (11,15.03) (12,8.92) (13,12.49) (14,8.46) (15,6.10) (16,7.29) (17,7.29) (18,7.78) (19,7.50)
    (20,7.54) (21,6.11) (22,6.04) (23,6.16) (24,5.50) (25,9.59) (26,7.60) (27,5.71) (28,5.85) (29,5.01)
    (30,7.75) (31,8.43) (32,6.43) (33,6.35) (34,7.77) (35,5.85) (36,6.93) (37,7.93) (38,7.88) (39,7.65)
    (40,9.87) (41,8.18) (42,6.26) (43,7.19) (44,5.91) (45,6.26) (46,5.25) (47,6.85) (48,5.85) (49,6.62)
    (50,6.76) (51,6.51) (52,6.81) (53,6.43) (54,6.66) (55,7.90) (56,6.82) (57,5.21) (58,5.38) (59,6.90)
    (60,4.57) (61,4.25) (62,6.75) (63,4.67) (64,4.53) (65,3.77) (66,3.56) (67,0.09) (68,5.68) (69,5.22)
    (70,4.97) (71,6.45) (72,8.57) (73,6.20) (74,3.83) (75,2.44) (76,0.51) (77,1.10) (78,5.89) (79,2.04)
    (80,4.49) (81,1.69) (82,-0.74) (83,0.60) (84,5.35) (85,3.75) (86,2.15) (87,6.59) (88,5.64) (89,5.21)
    (90,4.35) (91,5.42) (92,5.61) (93,8.85) (94,-3.23) (95,-2.95) (96,-5.10) (97,-1.13) (98,-5.69) (99,-1.28)
    (100,-1.17)
};
\node[font=\footnotesize, anchor=south west] at (axis cs:11,15.1) {\texttt{,}\ \ (id 11)};
\node[font=\footnotesize, anchor=south west] at (axis cs:-0.6,14.4) {\texttt{!}};
\end{axis}
\end{tikzpicture}
```

Ids 0 to 93 are the printable ASCII characters, from `!` to `~`. The token id 11, a comma, is scored highest by the model, followed by token id 0, which is an exclamation point. Both of these are quite plausible as the next token:
-   Hello $\rightarrow$ Hello,...
-   Hello $\rightarrow$ Hello!...

There might be many more candidate tokens which would make sense given the prompt. Token generation is a stateful interaction, and each token affects the one after it. How then does one choose which token should go next?


##  Token Sampling
Consider the following lines of text, starting from the prompt "Hello":
-   Hello, I'm trying to create a function that takes a list of numbers and returns the sum of all the numbers in the list.
-   Hello, it is a great experience to have you here in the United States. We look forward to meeting you.

The first always picks the most likely token. The second was generated with settings that leave more room for creativity{{<sidenote>}}$T = 1.2$, $k = 50$, $p = 0.95$ and a seed of 11, cut off at the last complete sentence. The rest of this section explains what these do.{{</sidenote>}}. Which of the two seems like a more natural, more interesting sentence? Always picking the most likely token, also called **Greedy Decoding**, has a few downsides:
-   **There is only one answer.** The same prompt will always lead to the same text, no matter how many times I ask.
-   **It is short-sighted.** Choosing the most likely token at every step doesn't necessarily lead to the most likely sequence. A slightly worse token now could have led to a much better sentence, and greedy decoding will never find out.
-   **It can get stuck.** Once a phrase has been repeated, repeating it again becomes more likely, and with no randomness there is no way out of the loop. [The paper that introduced nucleus sampling](https://arxiv.org/abs/1904.09751) has plenty of examples of this.

The alternative is to pick the next token at random, with the odds decided by the logits. Let's now understand each step of the sampling process:
-   **Temperature scaling** sharpens or flattens the distribution.
-   **Softmax** turns the scaled logits into probabilities.
-   **$\mathrm{top}$-$k$ filtering** keeps only the $k$ most likely tokens.
-   **$\mathrm{top}$-$p$ filtering** trims those down to the smallest set that covers a fraction $p$ of the probability.
-   **Drawing** picks one of the tokens that are left.


###  Temperature scaling 
Temperature is a knob that controls how sharp or how flat the distribution is. Turning it means dividing every logit by the same number, $T$:
$$
z_i \leftarrow \frac{z_i}{T}
$$
The ranking of the tokens never changes, because dividing by a positive number preserves the order. What changes is how far apart they are. With $T < 1$ the logits are pushed away from each other. The favourites pull further ahead of the pack, and the distribution gets **sharper**. With $T > 1$ they are squeezed together. The distribution gets **flatter**, and tokens that were far behind are back in contention. $T = 1$ leaves everything as it was.

```tikz {packages="pgfplots"}
% alt: Three stem plots of the logits of token ids 0 to 100 divided by temperatures of 0.5, 1 and 2, on the same vertical scale.
% caption: The same logits divided by $T = 0.5$, $1$ and $2$. The order of the tokens never changes, only the gaps between them.
\begin{tikzpicture}
\begin{axis}[
  at={(0,-0.0cm)}, width=13.5cm, height=4.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=-13, ymax=33, xtick={0,10,...,100}, ytick={-10,0,10,20,30}, xticklabels={},
  ylabel={$z_i / T$}, clip=false
]
\draw[thin] (axis cs:-1,0) -- (axis cs:101,0);
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,28.24) (1,13.98) (2,8.41) (3,10.85) (4,5.52) (5,14.48) (6,9.44) (7,11.94) (8,11.64) (9,8.47)
    (10,11.57) (11,30.06) (12,17.83) (13,24.97) (14,16.93) (15,12.19) (16,14.58) (17,14.57) (18,15.57) (19,15.00)
    (20,15.08) (21,12.21) (22,12.07) (23,12.32) (24,10.99) (25,19.18) (26,15.21) (27,11.42) (28,11.69) (29,10.02)
    (30,15.51) (31,16.86) (32,12.86) (33,12.70) (34,15.54) (35,11.70) (36,13.86) (37,15.85) (38,15.76) (39,15.30)
    (40,19.74) (41,16.36) (42,12.52) (43,14.38) (44,11.83) (45,12.51) (46,10.50) (47,13.70) (48,11.70) (49,13.24)
    (50,13.53) (51,13.01) (52,13.62) (53,12.86) (54,13.31) (55,15.81) (56,13.64) (57,10.42) (58,10.77) (59,13.80)
    (60,9.13) (61,8.51) (62,13.50) (63,9.34) (64,9.07) (65,7.53) (66,7.13) (67,0.18) (68,11.37) (69,10.44)
    (70,9.95) (71,12.91) (72,17.13) (73,12.40) (74,7.66) (75,4.89) (76,1.02) (77,2.19) (78,11.78) (79,4.07)
    (80,8.99) (81,3.38) (82,-1.47) (83,1.20) (84,10.70) (85,7.50) (86,4.29) (87,13.17) (88,11.29) (89,10.42)
    (90,8.70) (91,10.83) (92,11.23) (93,17.69) (94,-6.46) (95,-5.91) (96,-10.20) (97,-2.27) (98,-11.38) (99,-2.56)
    (100,-2.34)
};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 0.5$};
\end{axis}
\begin{axis}[
  at={(0,-3.5cm)}, width=13.5cm, height=4.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=-13, ymax=33, xtick={0,10,...,100}, ytick={-10,0,10,20,30}, xticklabels={},
  ylabel={$z_i / T$}, clip=false
]
\draw[thin] (axis cs:-1,0) -- (axis cs:101,0);
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,14.12) (1,6.99) (2,4.20) (3,5.42) (4,2.76) (5,7.24) (6,4.72) (7,5.97) (8,5.82) (9,4.23)
    (10,5.79) (11,15.03) (12,8.92) (13,12.49) (14,8.46) (15,6.10) (16,7.29) (17,7.29) (18,7.78) (19,7.50)
    (20,7.54) (21,6.11) (22,6.04) (23,6.16) (24,5.50) (25,9.59) (26,7.60) (27,5.71) (28,5.85) (29,5.01)
    (30,7.75) (31,8.43) (32,6.43) (33,6.35) (34,7.77) (35,5.85) (36,6.93) (37,7.93) (38,7.88) (39,7.65)
    (40,9.87) (41,8.18) (42,6.26) (43,7.19) (44,5.91) (45,6.26) (46,5.25) (47,6.85) (48,5.85) (49,6.62)
    (50,6.76) (51,6.51) (52,6.81) (53,6.43) (54,6.66) (55,7.90) (56,6.82) (57,5.21) (58,5.38) (59,6.90)
    (60,4.57) (61,4.25) (62,6.75) (63,4.67) (64,4.53) (65,3.77) (66,3.56) (67,0.09) (68,5.68) (69,5.22)
    (70,4.97) (71,6.45) (72,8.57) (73,6.20) (74,3.83) (75,2.44) (76,0.51) (77,1.10) (78,5.89) (79,2.04)
    (80,4.49) (81,1.69) (82,-0.74) (83,0.60) (84,5.35) (85,3.75) (86,2.15) (87,6.59) (88,5.64) (89,5.21)
    (90,4.35) (91,5.42) (92,5.61) (93,8.85) (94,-3.23) (95,-2.95) (96,-5.10) (97,-1.13) (98,-5.69) (99,-1.28)
    (100,-1.17)
};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 1$};
\end{axis}
\begin{axis}[
  at={(0,-7.0cm)}, width=13.5cm, height=4.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=-13, ymax=33, xtick={0,10,...,100}, ytick={-10,0,10,20,30},
  xlabel={token id}, ylabel={$z_i / T$}, clip=false
]
\draw[thin] (axis cs:-1,0) -- (axis cs:101,0);
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,7.06) (1,3.50) (2,2.10) (3,2.71) (4,1.38) (5,3.62) (6,2.36) (7,2.99) (8,2.91) (9,2.12)
    (10,2.89) (11,7.51) (12,4.46) (13,6.24) (14,4.23) (15,3.05) (16,3.65) (17,3.64) (18,3.89) (19,3.75)
    (20,3.77) (21,3.05) (22,3.02) (23,3.08) (24,2.75) (25,4.80) (26,3.80) (27,2.86) (28,2.92) (29,2.50)
    (30,3.88) (31,4.22) (32,3.22) (33,3.18) (34,3.89) (35,2.92) (36,3.46) (37,3.96) (38,3.94) (39,3.83)
    (40,4.94) (41,4.09) (42,3.13) (43,3.59) (44,2.96) (45,3.13) (46,2.63) (47,3.43) (48,2.93) (49,3.31)
    (50,3.38) (51,3.25) (52,3.40) (53,3.21) (54,3.33) (55,3.95) (56,3.41) (57,2.60) (58,2.69) (59,3.45)
    (60,2.28) (61,2.13) (62,3.37) (63,2.33) (64,2.27) (65,1.88) (66,1.78) (67,0.04) (68,2.84) (69,2.61)
    (70,2.49) (71,3.23) (72,4.28) (73,3.10) (74,1.91) (75,1.22) (76,0.26) (77,0.55) (78,2.94) (79,1.02)
    (80,2.25) (81,0.85) (82,-0.37) (83,0.30) (84,2.67) (85,1.87) (86,1.07) (87,3.29) (88,2.82) (89,2.60)
    (90,2.17) (91,2.71) (92,2.81) (93,4.42) (94,-1.62) (95,-1.48) (96,-2.55) (97,-0.57) (98,-2.84) (99,-0.64)
    (100,-0.58)
};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 2$};
\end{axis}
\end{tikzpicture}
```

Take the two front-runners, `,` and `!`. At $T = 1$, the comma leads by 0.91. At $T = 0.5$ the lead doubles to 1.81, and at $T = 2$ it halves to 0.45. These may look like small differences, but the ratio of two probabilities depends *exponentially* on the gap between their logits:
$$
\frac{p_i}{p_j} = e^{(z_i - z_j)/T}
$$
So at $T = 1$, the comma is 2.5 times as likely as the exclamation point. Sharpen the distribution with $T = 0.5$ and that becomes 6.1 times. Flatten it with $T = 2$ and it drops to 1.6 times, which gives the underdog a real chance.

$T = 0$ is a special case. Dividing by zero is not possible, but it's easy to see where things are headed as $T$ gets close to it. The distribution keeps getting sharper: by $T = 0.1$, the comma already has a probability of 0.9999. In the limit it has all of it, and the next token $x_t$ is simply the one with the largest logit:
$$
x_t = \underset{i}{\mathrm{argmax}}\; z_i
$$

```tikz {packages="pgfplots"}
% alt: Stem plot of the distribution at temperature 0. Token 11, the comma, has probability 1 and every other token has 0.
% caption: $T = 0$: all of the probability sits on the token with the largest logit.
\begin{tikzpicture}
\begin{axis}[
  width=13.5cm, height=4.6cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=0, ymax=1.15, xtick={0,10,...,100}, ytick={0,0.5,1},
  xlabel={token id}, ylabel={$p_i$}, clip=false
]
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,0) (1,0) (2,0) (3,0) (4,0) (5,0) (6,0) (7,0) (8,0) (9,0)
    (10,0) (11,1) (12,0) (13,0) (14,0) (15,0) (16,0) (17,0) (18,0) (19,0)
    (20,0) (21,0) (22,0) (23,0) (24,0) (25,0) (26,0) (27,0) (28,0) (29,0)
    (30,0) (31,0) (32,0) (33,0) (34,0) (35,0) (36,0) (37,0) (38,0) (39,0)
    (40,0) (41,0) (42,0) (43,0) (44,0) (45,0) (46,0) (47,0) (48,0) (49,0)
    (50,0) (51,0) (52,0) (53,0) (54,0) (55,0) (56,0) (57,0) (58,0) (59,0)
    (60,0) (61,0) (62,0) (63,0) (64,0) (65,0) (66,0) (67,0) (68,0) (69,0)
    (70,0) (71,0) (72,0) (73,0) (74,0) (75,0) (76,0) (77,0) (78,0) (79,0)
    (80,0) (81,0) (82,0) (83,0) (84,0) (85,0) (86,0) (87,0) (88,0) (89,0)
    (90,0) (91,0) (92,0) (93,0) (94,0) (95,0) (96,0) (97,0) (98,0) (99,0)
    (100,0)
};
\node[font=\footnotesize, anchor=west] at (axis cs:12,1) {\texttt{,}\ \ (id 11)};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 0$};
\end{axis}
\end{tikzpicture}
```

This is greedy decoding again. There is nothing left to choose from, so setting $T = 0$ is understood to mean "take the `argmax` and skip the remaining steps".

For any other temperature, what we have now is still a list of scores, only stretched or squashed. Some of them are negative, and they don't add up to 1, so we can't draw a token from them just yet. They have to be turned into probabilities first, and that is the job of the softmax.

###  Softmax over the scaled logits 
The softmax turns the scaled logits into a probability distribution: every value is positive, and all 151936 of them add up to 1.
$$
p_i = \frac{e^{(z_i - m)/T}}{\displaystyle\sum_{j} e^{(z_j - m)/T}}, \qquad m = \max_j z_j
$$
Subtracting the maximum $m$ doesn't change the result, as it cancels out between the numerator and the denominator. It keeps the largest exponent at 0, so `expf` can't overflow. In `qwen.c` the temperature and the softmax are handled in the same loop:
```c
f32 denom = 0;
f32 inv_temp = 1.0f / temp;
f32 max = logits[max_index];
for(size_t i = 0; i < vocab_size; i++){
    logits[i] = expf((logits[i] - max) * inv_temp);
    denom += logits[i];
}
denom = 1.0f / denom;
for(size_t i = 0; i < vocab_size; i++)
    logits[i] = logits[i] * denom;
```

```tikz {packages="pgfplots"}
% alt: Three stem plots of the probabilities of token ids 0 to 100 at temperatures 0.5, 1 and 2. The comma falls from 0.68 to 0.24 to 0.008.
% caption: Probabilities after the softmax, for token ids 0 to 100. The softmax runs over all 151936 tokens, so the stems in a panel don't add up to 1.
\begin{tikzpicture}
\begin{axis}[
  at={(0,-0.0cm)}, width=13.5cm, height=4.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=0, ymax=0.78, xtick={0,10,...,100}, ytick={0,0.25,0.5,0.75}, xticklabels={},
  ylabel={$p_i$}, clip=false
]
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,0.1114) (1,0.0000) (2,0.0000) (3,0.0000) (4,0.0000) (5,0.0000) (6,0.0000) (7,0.0000) (8,0.0000) (9,0.0000)
    (10,0.0000) (11,0.6840) (12,0.0000) (13,0.0042) (14,0.0000) (15,0.0000) (16,0.0000) (17,0.0000) (18,0.0000) (19,0.0000)
    (20,0.0000) (21,0.0000) (22,0.0000) (23,0.0000) (24,0.0000) (25,0.0000) (26,0.0000) (27,0.0000) (28,0.0000) (29,0.0000)
    (30,0.0000) (31,0.0000) (32,0.0000) (33,0.0000) (34,0.0000) (35,0.0000) (36,0.0000) (37,0.0000) (38,0.0000) (39,0.0000)
    (40,0.0000) (41,0.0000) (42,0.0000) (43,0.0000) (44,0.0000) (45,0.0000) (46,0.0000) (47,0.0000) (48,0.0000) (49,0.0000)
    (50,0.0000) (51,0.0000) (52,0.0000) (53,0.0000) (54,0.0000) (55,0.0000) (56,0.0000) (57,0.0000) (58,0.0000) (59,0.0000)
    (60,0.0000) (61,0.0000) (62,0.0000) (63,0.0000) (64,0.0000) (65,0.0000) (66,0.0000) (67,0.0000) (68,0.0000) (69,0.0000)
    (70,0.0000) (71,0.0000) (72,0.0000) (73,0.0000) (74,0.0000) (75,0.0000) (76,0.0000) (77,0.0000) (78,0.0000) (79,0.0000)
    (80,0.0000) (81,0.0000) (82,0.0000) (83,0.0000) (84,0.0000) (85,0.0000) (86,0.0000) (87,0.0000) (88,0.0000) (89,0.0000)
    (90,0.0000) (91,0.0000) (92,0.0000) (93,0.0000) (94,0.0000) (95,0.0000) (96,0.0000) (97,0.0000) (98,0.0000) (99,0.0000)
    (100,0.0000)
};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 0.5$};
\node[font=\footnotesize, anchor=south west] at (axis cs:11,0.684) {0.684};
\end{axis}
\begin{axis}[
  at={(0,-3.5cm)}, width=13.5cm, height=4.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=0, ymax=0.78, xtick={0,10,...,100}, ytick={0,0.25,0.5,0.75}, xticklabels={},
  ylabel={$p_i$}, clip=false
]
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,0.0983) (1,0.0001) (2,0.0000) (3,0.0000) (4,0.0000) (5,0.0001) (6,0.0000) (7,0.0000) (8,0.0000) (9,0.0000)
    (10,0.0000) (11,0.2435) (12,0.0005) (13,0.0192) (14,0.0003) (15,0.0000) (16,0.0001) (17,0.0001) (18,0.0002) (19,0.0001)
    (20,0.0001) (21,0.0000) (22,0.0000) (23,0.0000) (24,0.0000) (25,0.0011) (26,0.0001) (27,0.0000) (28,0.0000) (29,0.0000)
    (30,0.0002) (31,0.0003) (32,0.0000) (33,0.0000) (34,0.0002) (35,0.0000) (36,0.0001) (37,0.0002) (38,0.0002) (39,0.0002)
    (40,0.0014) (41,0.0003) (42,0.0000) (43,0.0001) (44,0.0000) (45,0.0000) (46,0.0000) (47,0.0001) (48,0.0000) (49,0.0001)
    (50,0.0001) (51,0.0000) (52,0.0001) (53,0.0000) (54,0.0001) (55,0.0002) (56,0.0001) (57,0.0000) (58,0.0000) (59,0.0001)
    (60,0.0000) (61,0.0000) (62,0.0001) (63,0.0000) (64,0.0000) (65,0.0000) (66,0.0000) (67,0.0000) (68,0.0000) (69,0.0000)
    (70,0.0000) (71,0.0000) (72,0.0004) (73,0.0000) (74,0.0000) (75,0.0000) (76,0.0000) (77,0.0000) (78,0.0000) (79,0.0000)
    (80,0.0000) (81,0.0000) (82,0.0000) (83,0.0000) (84,0.0000) (85,0.0000) (86,0.0000) (87,0.0001) (88,0.0000) (89,0.0000)
    (90,0.0000) (91,0.0000) (92,0.0000) (93,0.0005) (94,0.0000) (95,0.0000) (96,0.0000) (97,0.0000) (98,0.0000) (99,0.0000)
    (100,0.0000)
};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 1$};
\node[font=\footnotesize, anchor=south west] at (axis cs:11,0.244) {0.244};
\end{axis}
\begin{axis}[
  at={(0,-7.0cm)}, width=13.5cm, height=4.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=-1, xmax=101, ymin=0, ymax=0.78, xtick={0,10,...,100}, ytick={0,0.25,0.5,0.75},
  xlabel={token id}, ylabel={$p_i$}, clip=false
]
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=0.9pt] coordinates {
    (0,0.0053) (1,0.0002) (2,0.0000) (3,0.0001) (4,0.0000) (5,0.0002) (6,0.0000) (7,0.0001) (8,0.0001) (9,0.0000)
    (10,0.0001) (11,0.0084) (12,0.0004) (13,0.0024) (14,0.0003) (15,0.0001) (16,0.0002) (17,0.0002) (18,0.0002) (19,0.0002)
    (20,0.0002) (21,0.0001) (22,0.0001) (23,0.0001) (24,0.0001) (25,0.0006) (26,0.0002) (27,0.0001) (28,0.0001) (29,0.0001)
    (30,0.0002) (31,0.0003) (32,0.0001) (33,0.0001) (34,0.0002) (35,0.0001) (36,0.0001) (37,0.0002) (38,0.0002) (39,0.0002)
    (40,0.0006) (41,0.0003) (42,0.0001) (43,0.0002) (44,0.0001) (45,0.0001) (46,0.0001) (47,0.0001) (48,0.0001) (49,0.0001)
    (50,0.0001) (51,0.0001) (52,0.0001) (53,0.0001) (54,0.0001) (55,0.0002) (56,0.0001) (57,0.0001) (58,0.0001) (59,0.0001)
    (60,0.0000) (61,0.0000) (62,0.0001) (63,0.0000) (64,0.0000) (65,0.0000) (66,0.0000) (67,0.0000) (68,0.0001) (69,0.0001)
    (70,0.0001) (71,0.0001) (72,0.0003) (73,0.0001) (74,0.0000) (75,0.0000) (76,0.0000) (77,0.0000) (78,0.0001) (79,0.0000)
    (80,0.0000) (81,0.0000) (82,0.0000) (83,0.0000) (84,0.0001) (85,0.0000) (86,0.0000) (87,0.0001) (88,0.0001) (89,0.0001)
    (90,0.0000) (91,0.0001) (92,0.0001) (93,0.0004) (94,0.0000) (95,0.0000) (96,0.0000) (97,0.0000) (98,0.0000) (99,0.0000)
    (100,0.0000)
};
\node[font=\small, anchor=north east] at (rel axis cs:1,1) {$T = 2$};
\node[font=\footnotesize, anchor=south west] at (axis cs:11,0.008) {0.008};
\end{axis}
\end{tikzpicture}
```

The exponential is brutal to anything that isn't near the top. In the first plot, most of these tokens had respectable logits between 4 and 8. After the softmax, all but two or three of them are indistinguishable from zero.

The panel for $T = 2$ looks empty because the probability has been spread thinly over the whole vocabulary. The comma is still the most likely token, but with a probability of just 0.008. The 40 most likely tokens put together only have 7.5% of the total, and the rest is shared by more than 150,000 tokens, most of which would make no sense here.

This long tail is a problem at normal temperatures too. Each token in it is very unlikely, but there are a lot of them. At $T = 1$, the tokens outside the top 20 hold 24% of the probability, so about one draw in four would come from there. The next two steps exist to cut the tail off.

###  $\mathrm{top}$-$k$ filtering
Sort the tokens by probability, keep the first $k$, and mask the rest:
$$
p_i \leftarrow
\begin{cases}
p_i & \text{if } i \text{ is among the } k \text{ most likely tokens} \\
0 & \text{otherwise}
\end{cases}
$$
In terms of the logits, masking a token is the same as setting its logit to $-\infty$. From here on, I'll use $T = 1$ and $k = 20$, and arrange the tokens by rank instead of by id:

```tikz {packages="pgfplots"}
% alt: Stem plot of the 30 largest logits in descending order. The first 20 are kept and the other 10 are greyed out.
% caption: The 30 largest logits, sorted, with $k = 20$. The greyed-out tokens are masked. Labels leave out leading spaces; `U+FF0C` is the full-width comma.
\begin{tikzpicture}
\begin{axis}[
  width=13.5cm, height=6.2cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=0.3, xmax=30.7, ymin=0, ymax=17,
  xtick={1,...,30}, xticklabels={{\texttt{,}},{\texttt{!}},{\texttt{I}},{\texttt{U+FF0C}},{\texttt{everyone}},{\texttt{there}},{\texttt{,\textbackslash n\textbackslash n}},{\texttt{and}},{\texttt{.}},{\texttt{,\textbackslash n}},{\texttt{all}},{\texttt{guys}},{\texttt{\textbackslash n\textbackslash n}},{\texttt{my}},{\texttt{friends}},{\texttt{i}},{\texttt{Everyone}},{\texttt{\textbackslash n}},{\texttt{everybody}},{\texttt{Friends}},{\texttt{again}},{\texttt{we}},{\texttt{!\textbackslash n\textbackslash n}},{\texttt{world}},{\texttt{the}},{\texttt{World}},{\texttt{All}},{\texttt{Guest}},{\texttt{please}},{\texttt{people}}},
  x tick label style={rotate=90, anchor=east, font=\scriptsize},
  ylabel={logit $z_i$}, clip=false
]
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=1.2pt] coordinates {
    (1,15.03) (2,14.12) (3,13.84) (4,13.80) (5,13.49) (6,13.10) (7,12.83) (8,12.75) (9,12.49) (10,12.28)
    (11,12.20) (12,12.15) (13,11.91) (14,11.79) (15,11.79) (16,11.69) (17,11.52) (18,11.47) (19,11.44) (20,11.37)
};
\addplot[ycomb, black!35, line width=0.4pt, mark=*, mark size=1.2pt] coordinates {
    (21,11.14) (22,11.10) (23,11.01) (24,10.97) (25,10.90) (26,10.80) (27,10.65) (28,10.57) (29,10.46) (30,10.45)
};
\draw[dashed] (axis cs:20.5,0) -- (axis cs:20.5,16) node[above, font=\small] {$k = 20$};
\end{axis}
\end{tikzpicture}
```

These are mostly decent ways to continue from "Hello", which is reassuring. `qwen.c` doesn't write any zeros: it sorts an array of (probability, index) pairs with `qsort`, and never looks past the first $k$ entries.

The weakness of $\mathrm{top}$-$k$ is that $k$ is fixed, whatever the distribution looks like. There is hardly any difference between the 20th token, `Friends` at 11.37, and the 21st, `again` at 11.14, but one stays and the other goes. And when the model is almost certain of the next token, $k = 20$ still lets in 19 others.

###  $\mathrm{top}$-$p$, or, nucleus sampling
$\mathrm{top}$-$p$, introduced as nucleus sampling in [this paper](https://arxiv.org/abs/1904.09751), lets the distribution decide how many tokens to keep. Walk down the sorted list, adding up the probabilities, and stop as soon as the total reaches $p$. The tokens visited so far are the **nucleus**: the smallest set of tokens whose cumulative probability is at least $p$. With the tokens sorted so that $p_1 \geq p_2 \geq \dots$, the size of the nucleus is
$$
n = \min \left\{ m \;:\; \sum_{i=1}^{m} p_i \;\geq\; p \cdot S_k \right\}, \qquad S_k = \sum_{i=1}^{k} p_i
$$
$S_k$ is there because $\mathrm{top}$-$k$ has already thrown some of the probability away. The 20 survivors only add up to $S_k = 0.756$, so $p = 0.9$ has to mean 90% of what is left. The code multiplies the threshold by $S_k$ instead of dividing every probability by it:
```c
f32 s_p = 0.0f;
i32 cutoff = topk;
for(i32 i = 0; i < topk; i++){
    s_p += buf[i].prob;
    if(s_p >= top_p * s_k){
        cutoff = i + 1;
        break;
    }
}
```

```tikz {packages="pgfplots"}
% alt: Probabilities of the 20 tokens kept by top-k as stems, with their running total as a staircase. The total crosses 0.9 at token 12 and the later tokens are greyed out.
% caption: The stems are the probabilities of the 20 tokens left after top-$k$, rescaled to add up to 1. The staircase is their running total, which first reaches $p = 0.9$ at token 12.
\begin{tikzpicture}
\begin{axis}[
  width=13.5cm, height=7cm,
  axis lines=left, axis line style={-}, tick align=outside, tick style={black, thin},
  ticklabel style={font=\footnotesize}, label style={font=\small}, title style={font=\small},
  xmin=0.3, xmax=20.7, ymin=0, ymax=1.08, ytick={0,0.2,0.4,0.6,0.8,1},
  xtick={1,...,20}, xticklabels={{\texttt{,}},{\texttt{!}},{\texttt{I}},{\texttt{U+FF0C}},{\texttt{everyone}},{\texttt{there}},{\texttt{,\textbackslash n\textbackslash n}},{\texttt{and}},{\texttt{.}},{\texttt{,\textbackslash n}},{\texttt{all}},{\texttt{guys}},{\texttt{\textbackslash n\textbackslash n}},{\texttt{my}},{\texttt{friends}},{\texttt{i}},{\texttt{Everyone}},{\texttt{\textbackslash n}},{\texttt{everybody}},{\texttt{Friends}}},
  x tick label style={rotate=90, anchor=east, font=\scriptsize},
  ylabel={probability}, clip=false
]
\addplot[ycomb, black, line width=0.4pt, mark=*, mark size=1.2pt] coordinates {
    (1,0.3222) (2,0.1300) (3,0.0977) (4,0.0947) (5,0.0692) (6,0.0470) (7,0.0359) (8,0.0330) (9,0.0254) (10,0.0207)
    (11,0.0191) (12,0.0180)
};
\addplot[ycomb, black!35, line width=0.4pt, mark=*, mark size=1.2pt] coordinates {
    (13,0.0143) (14,0.0127) (15,0.0126) (16,0.0114) (17,0.0097) (18,0.0092) (19,0.0089) (20,0.0083)
};
\addplot[const plot mark mid, black, line width=0.6pt] coordinates {
    (1,0.3222) (2,0.4523) (3,0.5500) (4,0.6446) (5,0.7138) (6,0.7609) (7,0.7968) (8,0.8298) (9,0.8551) (10,0.8758)
    (11,0.8949) (12,0.9129) (13,0.9272) (14,0.9399) (15,0.9525) (16,0.9639) (17,0.9736) (18,0.9828) (19,0.9917) (20,1.0000)
};
\draw[dashed] (axis cs:0.3,0.9) node[above right, font=\small] {$p = 0.9$} -- (axis cs:20.7,0.9);
\node[font=\small, anchor=north west] at (axis cs:7.7,0.68) {running total};
\end{axis}
\end{tikzpicture}
```

The running total is 0.895 after 11 tokens and 0.913 after 12, so the nucleus has 12 tokens in it and the other 8 are dropped.

The size of the nucleus follows the model's confidence. Without $\mathrm{top}$-$k$, $p = 0.9$ on these logits would keep 4 tokens at $T = 0.5$, 254 at $T = 1$ and 58,052 at $T = 2$. That last number is a good reason to use the two together: $\mathrm{top}$-$k$ puts a hard limit on the number of candidates, and $\mathrm{top}$-$p$ trims it further when the model is sure of itself.

###  Drawing 
What's left is to pick one of the 12 tokens at random, in proportion to their probabilities. Imagine laying them end to end on a line, each one as long as its probability. The line has a total length of $S_p = 0.690$. Throw a dart at it, and return the token that it lands on:
$$
\begin{aligned}
u &= r \cdot S_p, \qquad r \sim \mathcal{U}[0, 1) \\
x_t &= \text{the first token whose running total} \geq u
\end{aligned}
$$
Multiplying $r$ by $S_p$ does the job of renormalizing the probabilities one final time. For example, $r = 0.75$ gives $u = 0.517$. The running total is 0.487 after the fourth token and 0.539 after the fifth, so the next token is ` everyone`.
```c
f32 u = randf32(rand_seed) * s_p;
s_p = 0.0f;
for(i32 i = 0; i < cutoff; i++){
    s_p += buf[i].prob;
    if(s_p >= u)
        return buf[i].idx;
}
```
$r$ comes from `randf32()`, a small [xorshift](https://en.wikipedia.org/wiki/Xorshift) generator. It isn't really random: it takes a 64 bit integer, scrambles it with three shifts and XORs, and uses the top 24 bits of the result to make a float. The scrambled integer is written back through the `rand_seed` pointer, and becomes the starting point for the next draw.

The seed is the value the generator starts from, so it fixes the entire sequence of random numbers. The same prompt, settings and seed will generate the same text every time, which makes a sampled output reproducible. Changing the seed changes the text. Here is what `qwen.c` generates from "Hello" with $T = 1$, $k = 20$ and $p = 0.9$, up to a length of 14 tokens{{<sidenote>}}All three start with a comma, and that isn't a coincidence. When the seed is a small number, the first output of xorshift is practically zero, so the first draw always lands on the most likely token. It takes a few draws for the numbers to spread out.{{</sidenote>}}:

| Seed | Output |
| :--- | :----- |
| 1 | Hello, I am writing a book and have to use a word from |
| 2 | Hello, I'm a new user here on StackOverflow. I |
| 3 | Hello, I have a question. I'm a newbie to Python and |


##  Autoregressive Decoding and `qwen.c`
I choose to interpret autoregressive decoding as a layer on top of the LLM, a loop encapsulating the model itself. The model is a function that maps a sequence of tokens to a vector of logits. The loop picks one token using those logits, appends it to the sequence, and calls the model again with the longer sequence:
$$
\underbrace{x_t}_{\text{next token}} \;\underset{\text{is drawn from}}{\sim}\; P(\,\text{token} \mid \underbrace{x_0, x_1, \dots, x_{t-1}}_{\text{all the tokens so far}}\,)
$$
The next token $x_t$ is drawn at random from $P$, a distribution which gives every token in the vocabulary a probability given all the tokens so far. 

For the prompt "Hello" and $T = 1$, the softmax gave the comma a probability of $P(\text{``,''} \mid \text{``Hello''}) = 0.244$. 
If the comma is drawn, it joins the sequence, and the token after it comes from a new distribution, $P(\text{token} \mid \text{``Hello''},\, \text{``,''})$.

It is *autoregressive* because each token is predicted from the ones before it, including those the model generated itself. The model has no memory of having made a choice. A token it generated and a token I typed look exactly the same to it, so an odd choice early on affects everything that comes after. Again, the LLM itself is stateless while autoregressive decoding is stateful. 

Let's take a look at the token generation loop:

```tikz {libraries="arrows.meta,shapes.geometric,fit" caption="Each pass through this loop runs the token sequence through the model once and appends one token."}
\begin{tikzpicture}[
  >={Stealth[length=5pt]},
  every node/.style={font=\small, align=center},
  box/.style={draw, rounded corners=2pt, minimum width=4.2cm, minimum height=0.95cm, inner sep=3pt},
  dec/.style={draw, diamond, aspect=2.4, inner sep=1pt},
  lbl/.style={font=\footnotesize},
  line width=0.5pt
]
  % main loop (left)
  \node[box] (prompt) at (0,0)     {prompt tokens\\ $x_0, x_1, \dots, x_{t-1}$};
  \node[dec] (check)  at (0,-2)    {$t <$ max\_tokens?};
  \node[box] (model)  at (0,-4)    {model forward pass\\ on $x_0, \dots, x_{t-1}$};
  \node[box] (append) at (0,-11.4) {append $x_t$ to the sequence\\ $t \leftarrow t + 1$};

  % right column: stop, then the sampling strategy
  \node[box] (stop)    at (6,-2)     {stop: return\\ $x_0, \dots, x_{t-1}$};
  \node[box] (logits)  at (6,-4)     {logits $z$\\ one score per vocab token};
  \node[box] (temp)    at (6,-6)     {temperature scaling\\ $z_i \leftarrow z_i / T$};
  \node[box] (softmax) at (6,-7.35)  {softmax\\ $p_i = e^{z_i} / \sum_j e^{z_j}$};
  \node[box] (topk)    at (6,-8.7)   {top-$k$: keep the $k$\\ most likely tokens};
  \node[box] (topp)    at (6,-10.05) {top-$p$: keep the fewest\\ tokens with $\sum p_i \geq p$};
  \node[box] (sample)  at (6,-11.4)  {sample $x_t \sim p$};

  \node[draw, dashed, rounded corners=4pt, fit=(temp) (sample), inner sep=7pt] (strategy) {};
  \node[lbl, anchor=north] at (strategy.south) {sampling strategy};

  \draw[->] (prompt) -- (check);
  \draw[->] (check) -- node[lbl, right] {yes} (model);
  \draw[->] (check) -- node[lbl, above] {no} (stop);
  \draw[->] (model) -- (logits);
  \draw[->] (logits) -- (strategy.north -| logits);
  \draw[->] (temp) -- (softmax);
  \draw[->] (softmax) -- (topk);
  \draw[->] (topk) -- (topp);
  \draw[->] (topp) -- (sample);
  \draw[->] (strategy.west |- sample) -- (append.east |- sample);
  \draw[->] (append.west) -- ++(-0.6,0) |- (check.west);
\end{tikzpicture}
```

The loop ends when the sequence reaches its maximum length. `qwen.c` also stops if the model picks the end-of-sequence token, which is how the model says that it's done.

The forward pass is deterministic: the same tokens give the same logits. Non-determinism in the output comes from the randomness introduced in the sampling strategy.


###  Putting it together 
`qwen_generate()` implements the loop from the flow chart. It allocates the buffers for the forward pass once, and then alternates between `qwen_forward()` and `sample_token()` until it runs out of room or the model decides to stop. `sample_token()` covers all five steps of token sampling. If the temperature is 0 or $k = 1$, it returns the `argmax` right away. Those are the defaults of the CLI, so `qwen.c` is greedy unless told otherwise.

```c
[[nodiscard]] QWEN_STATUS qwen_generate(QWEN* model, i32* token_ids, i32* seq_len,
                                        f32 temp, i32 top_k, f32 top_p, i32 max_seq_len,
                                        u64* rand_seed, QWEN_ARENA* arena){
    //    allocating the run state
    QWEN_RUN_STATE run_state = {};
    // mark is the usage of the arena after model loading
    size_t mark_pre_runstate = qwen_arena_mark(arena);
    QWEN_STATUS status = qwen_runstate_alloc(&run_state, arena, max_seq_len,
                                            HIDDEN_SIZE, NUM_KV_HEADS, NUM_ATTENTION_HEADS,
                                            INTERMEDIATE_SIZE, VOCAB_SIZE, 64);
    if(status != QWEN_OK){
        qwen_arena_reset_to(arena, mark_pre_runstate);
        QWEN_FAIL(status, "qwen_runstate_alloc() failed");
    }

    i32 next_token = 0;

    /*
    while the length of the sequence is lesser than max_sequence_len:
    -    generate a token
    -    append to the input token sequence
    -    sequence_length++
    */
    while(*seq_len < max_seq_len){
        status = qwen_forward(model, &run_state, token_ids, *seq_len, arena);
        if(status != QWEN_OK){
            qwen_arena_reset_to(arena, mark_pre_runstate);
            QWEN_FAIL(status, "qwen_model_forward() failed");
        }
        next_token = sample_token(run_state.logits, model->vocab_size,
                                      temp, top_k, top_p, rand_seed);
        if(next_token == model->eos_token_id)    break;
        token_ids[(*seq_len)++] = next_token;
    }
    return QWEN_OK;
}
```

As it stands, there is a glaring downside to this approach: every iteration runs the entire sequence through the model again, even though only one token is new. A token is only affected by the ones before it, so the keys and values computed for the earlier tokens never change. The model works them out from scratch anyway, and the longer the sequence gets, the more compute is wasted.

Enter the KV cache: store those keys and values once, and reuse them for every new token. Most of modern inference engineering relies on it, and I shall explore it in a future post.
