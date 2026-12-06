+++
date        = '2026-11-29T10:01:02+05:30'
draft       = false
title       = 'On the design of a _very_ tiny LLM inference engine' 
description = '_`qwen.c` part 1_'
tags        = ["machine-learning", "llm-inference", "c", "library-design"]
project     = 'qwen-c'
part        = 1
+++
I've decided that creating a inference engine for sub-1B parameter LLM is a worthwhile use of my time. Also an excellent use of my time is to implement this in **C23**, with as few dependencies as possible. Why get a library to do things for you when you can take a detour for a few days and come up with a bespoke solution tailored to your specific data, which will break the moment one tries to port it elsewhere?

Thus was born `qwen.c`, a (hopefully) small inference engine for [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B).

This post details exactly what I want to do, what the scope of my work will be, and what I count as a success. 
## Scope and Intentions
More than anything, this is meant as an exercise in learning how inference systems work. An exercise in self-edification. 
To prevent scope creep and infinite loops of effort - a common occurrence for the overzealous - let's define a state at which I will consider this project complete.

Inference should be as simple as providing options to a CLI:
```bash 
> ./qwen --input "Complete this sentence: The quick brown fox"
> "jumped over the lazy dog"
```

Parameters like temperature, top-p, top-k, random seed should also be exposed via CLI arguments: 
```bash 
> ./qwen --input "Complete this sentence: The quick brown fox" --temperature 0.9 --top_p 0.9 --top_k 5 --seed 256
```

Simple enough for a first pass. No streaming, no chat capability, no quantization. I will be focusing entirely on correctness, performance be damned. I will be adding these things as my code evolves, but at the moment, inference will happen in good old 32 bit floating points.

The current focus being correctness, I've already dumped some ground truth: per-layer outputs, token-ids, etc. from the reference python implementation provided by [HuggingFace](https://huggingface.co/Qwen/Qwen2.5-0.5B).

## Federalism and the design of `qwen.c`
I've come up with a rough sketch of the mental model of how  I can get something like this done: 

![Sketch of the qwen.c project structure](/diagrams/qwen_project_structure.svg)

Every layer in this stack depends on the one under it. I've decided to use an [arena allocator](https://en.wikipedia.org/wiki/Region-based_memory_management) backed by `mmap()` as the foundational layer, and the first thing to attack. More on this later. 

## Dependencies, Build System, Language Features
When I say that my dependencies must be _minimal_ I don't mean there should be _none_. Does `libc` count as a dependency? Does `clang` or `make`?  

Here are some ground rules: If a tool for this project is didactic in its creation, then I will implement it myself. If the didactic distracts me from my destination, I will offload it to a third party.

As of writing this post, the two major third party projects that `qwen.c` depends on are
- [jsmn](https://github.com/zserge/jsmn) for tokenizing and parsing JSON 
- BLAS via [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) for Linear Algebra and fast math 

My build system is provided by CMake for future cross compilation needs. Ambitious, I know. The toolchain is: 
- `cmake` version 4.3.0 (anything > 4.0.0 is supported)
- `clang` version 23.1.5 as my compiler of choice.
- `clangd` version 23.1.5 for LSP.

I'm building on Fedora, so `clang` uses `glibc` by default. Apple ships macOS with [`libSystem`](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man3/intro.3.html), and I don't foresee any issues with cross compilation among the POSIX cousins as long as I don't use any GNU specific extensions or system calls. This needs more deliberation later though. 
## A note on C23
I've noticed that veterans of the language online tend to stick to older, battle tested versions of the language. I, however, am neither experienced nor opinionated enough to appreciate that sentiment. [C23 has many features](https://en.wikipedia.org/wiki/C23_(C_standard_revision)) that I'm more than happy to use:

| Feature                                           | Notes on usage                                                                                                                                                                    |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nullptr`                                         | Replaces `NULL`, and has a real type (`nullptr_t`).                                                                                                                               |
| `constexpr` objects                               | Used to hold invariants across the projects. Replaces the `#define <invariant> <value>` method of declaring compile time constants.                                               |
| `[[nodiscard]]` and `[[nodiscard("msg")]]`        | Used to generate helpful compile time messages when the return state of a function is being ignored. This will be used extensively in the error handling strategy of the project. |
| `#elifdef`                                        | Shorthand for `#elif defined(...)`.                                                                                                                                               |
| `bool` / `true` / `false` as keywords             | `#include <stdbool.h` is now unnecessary.                                                                                                                                         |
| `<stdckdint.h>` (`ckd_add`, `ckd_sub`, `ckd_mul`) | Replaces handwritten integer overflow checks.                                                                                                                    |
| `typeof`                                          | Resolves the type of an argument at compile time. Can be used for a type generic arena allocator instead of per-type-instantiation                                                |
| `static_assert` on `constexpr`                    | Checking model invariants at compile time and deriving constants that size fixed arrays without relying on VLAs                                                                   |
| `typedef enum: <type> {<enum_body>}`              | Fixing the sizes of enums.                                                                                                                                                        |
| `stuct <struct_name> = {}`                        | Empty initialization of structs instead of manually setting default values for its members                                                                                        |
| `[[unsequenced]]` / `[[reproducible]]`            | Tell the optimizer that pure math helpers have no side effects, e.g. `silu`, RoPE frequency helpers and `bf16_to_f32`.                                                            |
| `#embed`                                          | Ship `config.json` and later the tokenizer vocab and merges inside the binary. GCC 15 and Clang 19 support it.                                                                    |
| `__has_include`                                   | Make BLAS optional with a plain C fallback matmul, instead of having CMake stop when BLAS isn't found.                                                                            |
| Digit separators                                  | Make large constants easier to read.                                                                                                              

------
This note will be updated as I progress on this journey. Any edits will be marked as such. 

