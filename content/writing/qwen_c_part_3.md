+++
date        = '2026-12-01T10:30:00+05:30'
draft       = true
title       = "Understanding qwen2.5-0.5B deeply"
description = "_Notes on the model architecture, forward pass and mathematics_"
tags        = ["machine-learning", "llm-inference", "transformers", "linear-algebra"]
project     = 'qwen-c'
+++

I'm breaking down the qwen2.5-0.5B (hereafter referred to simply as "the model" or "the llm") forward pass into three stages that every input has to be put through: 
1. Token Embedding lookup 
2. Hidden layers featuring GQA, SwiGLU MLPs
3. A language modelling head which finally outputs the next-token logits

## 1. Token Embedding
## 2. 24 Decoder Layers
### 2.1 Pre-Attention RMSNorm
### 2.2 Grouped-Query Attention
### 2.3 Pre-MLP RMSNorm & SwiGLU FFN 

## 3. Final Norm and Tied Language modeling head