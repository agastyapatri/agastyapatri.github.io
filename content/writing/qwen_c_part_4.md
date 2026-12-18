+++
date = '2026-12-18T18:26:38+05:30'
draft = true
title = "How do next-token predictors determine the next token?"
description = 'Understanding autoregressive decoding for the [`qwen.c`](https://github.com/agastyapatri/qwen.c) inference engine'
tags = ["llms"]
project     = 'qwen-c'
part        = 4
+++
-   include a flow chart from tokens -> model -> logits -> temperature scaling -> top_k -> top_p -> draw -> append to tokens
-   display the math behind what every step does
-   show how the logit probability distribution is changing as the temperature changes
-   show how temperature = 0 collapses the sampling to argmax 
-   explain the logic behind top_k + top_p. 
-   show how top_k and top_p affect the distribution of logits
---
In LLMs, like any other neural network, the [forward pass](https://agastyapatri.com/writing/qwen_c_part_2) really only just outputs a vector of logits, which are raw scores assigned to each token in the model's vocabulary. In the case of Qwen2.5-0.5B, this results in a vector of $[151936]$ unnormalized floats. Token generation is a step beyond this: a process by which the model is able to recursively generate a series of tokens which follow, logically, the ones that came before.

This process is broadly known as **autoregressive decoding**.


##  Interpreting logits
-   Section laying out an intuitive understanding of what logits are and how they are the scores of every token in the vocabulary

-   Insert a plot of what that looks like: x axis must be the token ids from 0 to 100. Y axis must be their raw logit values 

-   one-two line interpretation of that graph.



##  Autoregressive Decoding 
Describe the autoregressive process here 
-   softmax does  ""
-   top_k does ""
-   top_p does "" 








```tikz {libraries="arrows.meta,shapes.geometric,fit" caption="Each pass through this loop runs the token sequnce through model once and appends one token."}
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

Let's now understand each step of the sampling process.


##  Temperature scaling 
-   talk about the effect temperature has over the logits. 
-   show a plot of the logits post scaling
-   talk about how temp = 0 basically boils down to greedy sampling and `argmax`   
-   show a plot of that
-   talk about the downsides of temp = 0

##  Softmax over the scaled logits 
-   Talk about how the softmax function over the scaled logits 
-   Show a plot post softmax

##  $\mathrm{top}$-$k$: selecting the $k$ most likely tokens 
-   Short section: the k most likely tokens are kept and the rest are masked
-   show the plot of the logits post this op

##  $\mathrm{top}$-$p$, or, nucleus sampling 
-   explain the algorithm - based on p, the smallest set of tokens such that their cumulative probability >= p is selected 
-   show the plot of that, if possible 

##  drawing 
-   explain the role of the random seed and the next token generation


Show the code of `qwen_sample()`










