+++
date = '2026-12-18T18:26:38+05:30'
draft = true
title = "How do next-token predictors determine the next token?"
description = 'Implementing a sampling strategy for the [`qwen.c`](https://github.com/agastyapatri/qwen.c) inference engine'
tags = ["llms"]
+++
-   include a flow chart from tokens -> model -> logits -> temperature scaling -> top_k -> top_p -> draw -> append to tokens
-   display the math behind what every step does
-   show how the logit probability distribution is changing as the temperature changes
-   show how temperature = 0 collapses the sampling to argmax 
-   explain the logic behind top_k + top_p. 
-   show how top_k and top_p affect the distribution of logits

---
