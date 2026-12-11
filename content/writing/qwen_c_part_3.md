+++
date        = '2026-11-29T10:30:00+05:30'
draft       = true
title       = "Memory management for an LLM Inference Engine"
description = "_A summary of how [`qwen.c`](https://github.com/agastyapatri/qwen.c) acquires, lays out, uses and releases memory_"
tags        = ["systems", "llm-inference", "c", "memory"]
project     = 'qwen-c'
part        = 3
+++
1.  Write about why arena allocation was used
    -   Highlight how engines like `llama.cpp` use arena allocation 
2.  Dive into how arena allocation was implemented
    -   mention `mmap()` and `munmap()`
3.  Highlight the similarities and differences between `QWEN_ARENA` and the `llama.cpp` allocation strategy
4.  Example: allocating a 2 GiB f32 buffer.



Some changes need to be made: 
1.  Do not dive into the code as deeply as you want to 
2.  Use `llama.cpp` as a hook







----- 
LLM inference - at least the way I've envisoned it for `qwen.c` - requires large amounts of memory with an arbitrary lifetime. The standard practice in C is some sort of Dynamic memory allocation. An earlier, less educated version of me would have tried to `malloc` a bunch of nodes for the computational graph of the model, and would have had to traverse the graph, recursively freeing every node. Any inevitable bug on my part would lead to a memory leak that would compound from one token to the next. Not to mention, the risks of dangling pointers, use-after-frees, killing cache locality, memory fragmentation and bottlenecking. [A tale as old as time](https://agastyapatri.com/writing/microgpt-c). 

This post discusses arena allocators as a memory management strategy, what they bring to the table, and how one was implemented for [`qwen.c`](https://github.com/agastyapatri/qwen.c).

##  1. Arena Allocators
Arena allocators are a [strategy of managing memory](https://en.wikipedia.org/wiki/Region-based_memory_management) where a large contiguous chunk of memory is allocated up-front. Objects that require DMA derive their memory from the arena, and the entire pool of memory is deallocated at once when the memory is no longer required; in this case at the end of the program itself.

The memory is available as a single contiguous chunk, paired with an offset which tracks exactly how much memory is in use at a given point. Allocating memory for a new object is as simple as handing out the pointer at the offset and incrementing it by the size of the object. If the object needs to go out of scope, the offset is decremented and the object's memory becomes available to be overwritten by the next allocation{{<sidenote>}}A tiny downside is that individual objects cannot be deallocated from memory, they must be set to `nullptr` to avoid dangling pointers{{</sidenote>}}.


![A schematic of an arena allocator](/diagrams/arena_allocator_schematic.svg)


### 1.1 Why bother with this approach?
-   **Faster allocation (pointer bumping)**: Allocating from an arena usually just increments a pointer rather than searching free lists, taking locks, or running complex bookkeeping logic. Benchmarks and guides note bump allocation can take roughly 5–10 CPU cycles compared to 30–80 cycles for `malloc()`.

-   **Better [cache locality](https://en.wikipedia.org/wiki/Locality_of_reference)**: CPUs fetch memory one cache line at a time: 64 bytes on x86 and 128 bytes on Apple silicon. An arena places objects next to each other in allocation order, with no per-allocation headers between them, instead of scattering them across whatever free blocks the allocator finds. Objects that are allocated together and used together then share cache lines and sit on fewer pages, which raises the cache hit rate and helps the hardware prefetcher.

-   **Instant Cleanup**: The whole arena can be discarded at once instead of calling `free()` hundreds or thousands of times. That brings the deallocation complexity down to $O(1)$ from the [$O(V + E)$ of graph traversal](https://en.wikipedia.org/wiki/Topological_sorting).

-   **Simpler lifetimes and fewer cleanup bugs**: Grouping objects like intermediate tensors in an arena cuts down on tracking individual free() calls and reduces the chance of leaks or double-frees for that memory.

-   **Less fragmentation and syscall overhead**: Batching allocations through larger blocks reduces frequent system calls and avoids scattering small allocations across the heap.



### 1.2 Why [`mmap()`](https://man7.org/linux/man-pages/man2/mmap.2.html) is better than [`malloc()`](https://man7.org/linux/man-pages/man3/malloc.3.html) 
`mmap()` is a POSIX system call that maps memory directly into the [virtual memory](https://en.wikipedia.org/wiki/Virtual_memory) of a process.{{<sidenote>}}A discussion on `mmap()` and virtual memory is a detour{{</sidenote>}}

- **Page alignment is guaranteed**, so the base already satisfies the largest alignment the
  arena will ever hand out. After that, aligning the *offset* is enough.
- **Lazy commit.** 2 GiB of *virtual* address space is reserved, but physical pages are only
  supplied on first touch (page fault → zero-filled page). An unused tail costs nothing.
- **Zeroed for free.** Anonymous pages arrive zero-filled.
- **Returned to the OS immediately** on `munmap`, unlike `free`, which may keep memory in the
  process heap.

## My strategy: `QWEN_ARENA`

`qwen` never calls `malloc()` or `free()` for model data. Everything long-lived goes into a single **arena** (bump allocator), `QWEN_ARENA` in `src/qwen_utils.h`:

```c
/*
 * qwen arena allocator
 *
 * base    : pointer to the start of the memory pool
 * capacity: amount of memory in the pool 
 * offset  : tracker for the amount of memory currently  in use.
 * peak    : maximum amount of memory used in the pool 
 */
typedef struct {
	u8*    base;	//  pointer to an array of bytes. Each increment is exactly a 1 byte bump
	size_t capacity;
	size_t offset  ;
	size_t peak    ;
} QWEN_ARENA;
```

- **Reservation.** `qwen_arena_init()` rounds the capacity up to the page size and calls `mmap(MAP_PRIVATE | MAP_ANONYMOUS)`. `main.c` reserves 2 GiB. Pages are zeroed and committed lazily, so only memory that is actually touched costs RAM.
- **Allocation.** `arena_alloc_bytes()` rounds `offset` up to `MEMORY_ALIGNMENT` (64 bytes on Linux, 128 on Apple Silicon, one cache line), returns `base + offset` and bumps the offset. `peak` records the high-water mark, which is used to size the arena.
- **Rollback.** Individual frees are not supported. Functions take a `qwen_arena_mark()` on entry. If anything fails, `FAIL_RESET` calls `qwen_arena_reset_to(mark)`, so a failed load leaves no half-built state behind.
- **Release.** `qwen_arena_destroy()` returns the whole block with one `munmap()`.
- **Errors.** Runtime failures (the `mmap` fails, the arena is full) return a `QWEN_STATUS`. Bugs are caught by asserts.

The arena is laid out in load order:

//  INSERT MEMORY ARENA DIAGRAM HERE

```
[tensor metadata][QWEN_LAYER x 24][embed][layer 0..23 weights][final_norm]
```
Numbers quoted below were measured against the actual `src/assets/model.safetensors`
(988,097,824 bytes, 290 tensors, 494,032,768 parameters).

`qwen.c` does not call `malloc`/`free` anywhere in the engine. All long-lived memory comes from **one large anonymous `mmap` region** that a **bump (arena) allocator** manages. The model file
is **memory-mapped read-only** and is never copied wholesale. A small tensor descriptor table
(the "Describe" step) holds pointers *into* that file mapping. The "Materialize" step then
converts each bf16 tensor from the mapping into a freshly bumped, 64-byte-aligned `f32` buffer
in the arena. Individual allocations are never freed. A failed multi-step operation rolls the
arena back to a saved **mark**, and at shutdown the whole arena goes back to the OS with a single
`munmap`. The only other memory is stack memory: small fixed-size buffers and one VLA of JSON
tokens.

---

## 2. Memory sources: where every byte comes from

| Source                   | Created by                         | Freed by                   | Contents                                                                            | Size (measured)                |
| ------------------------ | ---------------------------------- | -------------------------- | ----------------------------------------------------------------------------------- | ------------------------------ |
| Anonymous `mmap` (arena) | `qwen_arena_init()`                | `qwen_arena_destroy()`     | Tensor descriptors, layer table, all f32 weights                                    | 2 GiB reserved, ~1.84 GiB used |
| File-backed `mmap`       | `qwen_safetensors_open()`          | `qwen_safetensors_close()` | The raw `model.safetensors` (header + bf16 data)                                    | 942 MiB (988,097,824 B)        |
| Stack VLA                | `qwen_safetensors_read_metadata()` | function return            | `jsmntok_t tokens[num_tokens]`                                                      | 3,364 tokens × 16 B = 53,824 B |
| Stack fixed buffers      | `qwen_model_load()` etc.           | scope exit                 | `char input_layernorm_weight[64]`, `jsmn_parser`, locals                            | bytes                          |
| Static storage           | compile time                       | never                      | `constexpr` config (`HIDDEN_SIZE`, `VOCAB_SIZE`, …), CLI option table               | bytes                          |
| `argv`                   | the OS                             | process exit               | CLI string values. `QWEN_CLI_CONFIG.input` *borrows* `argv[i]` and does not copy it | ≤ 256 chars (checked)          |

There is **no heap allocation** in the C engine. `jsmn` is used precisely because it allocates
nothing (`docs/safetensors.md` compares it with cJSON, which "relies heavily on `malloc`").

---

## 3. The arena allocator (`QWEN_ARENA`)

### 3.1 The struct

```c
typedef struct {
    u8*    base;      // start of the pool; u8 so arithmetic is in bytes
    size_t capacity;  // pool size, rounded up to a page multiple
    size_t offset;    // bytes in use (the bump pointer)
    size_t peak;      // high-water mark of offset, used to size the arena
} QWEN_ARENA;
```
(`src/qwen_utils.h:213-218`)

The arena is a plain value type. `main.c` puts it on the stack (`QWEN_ARENA ARENA;`) and
`reference/qwen_py.c` uses a file-scope static. There are no per-allocation headers, free lists
or size classes. An allocation is just `base + offset`.

### 3.2 API surface

| Function                                   | Returns       | Can fail at runtime?                    | Behaviour                                                        |
| ------------------------------------------ | ------------- | --------------------------------------- | ---------------------------------------------------------------- |
| `qwen_arena_init(arena, capacity)`         | `QWEN_STATUS` | Yes: `sysconf`/`mmap` failure, overflow | Reserves the pool                                                |
| `qwen_arena_alloc_f32(arena, &out, n)`     | `QWEN_STATUS` | Yes: arena full, overflow               | Typed bump for `n` floats                                        |
| `qwen_arena_alloc_u8(arena, &out, n)`      | `QWEN_STATUS` | Yes: arena full, overflow               | Typed bump for `n` bytes. Also used for struct arrays via a cast |
| `arena_alloc_bytes(...)` (static, private) | `QWEN_STATUS` | Yes                                     | The real allocator that both typed wrappers call                 |
| `qwen_arena_mark(arena)`                   | `size_t`      | No                                      | Returns the current `offset`                                     |
| `qwen_arena_reset_to(arena, mark)`         | `void`        | No. Misuse calls `exit()`               | Rolls `offset` back to `mark`                                    |
| `qwen_arena_destroy(arena)`                | `QWEN_STATUS` | Yes, in principle: `munmap`             | Unmaps the pool and zeroes the struct                            |

Every fallible function is marked `[[nodiscard]]`, so the compiler flags a status that is ignored.

### 3.4 Allocation (`arena_alloc_bytes`, `src/qwen_utils.h:541-568`)

```c
size_t aligned_offset = (arena->offset + (MEMORY_ALIGNMENT - 1)) & ~(MEMORY_ALIGNMENT - 1);
size_t available = (aligned_offset < arena->capacity) ? arena->capacity - aligned_offset : 0;
if (size > available) → QWEN_ARENA_FULL_ERROR
arena->offset = aligned_offset;
*out = arena->base + arena->offset;
arena->offset += size;
arena->peak = max(arena->peak, arena->offset);
```

Properties:
- **O(1)**: one add, one mask, one compare. No search.
- **At most `MEMORY_ALIGNMENT - 1` bytes of padding** are wasted per allocation.
- **Overflow-safe**: the comparison is written as `size > capacity - aligned_offset` rather
  than `aligned_offset + size > capacity`, so it cannot wrap. There is also an early
  `size > capacity` check.
- **`*out` is set to `nullptr` on every failure path**, so callers never see a stale pointer.
- **The offset is only committed after the capacity check passes**, so a failed allocation
  leaves the arena unchanged.
- The typed wrappers (`qwen_arena_alloc_f32`, `qwen_arena_alloc_u8`) first check
  `num > SIZE_MAX / sizeof(T)` so that `num * sizeof(T)` cannot overflow, then delegate.

### 3.5 Alignment policy

```c
#ifdef __APPLE__
    static constexpr size_t MEMORY_ALIGNMENT = 128;   // Apple M-series cache line
#elifdef __linux__
    static constexpr size_t MEMORY_ALIGNMENT = 64;    // x86 cache line
#else
    #error "Unsupported Platform"
#endif
```
(`src/qwen_utils.h:69-75`)

Every allocation is **cache-line aligned**, whatever its type. `docs/memory_management.md`
gives three reasons for this:
1. **Correctness.** A misaligned `float*` is undefined behaviour, and auto-vectorised loops may
   assume alignment.
2. **SIMD loads.** Aligned data lets aligned and unaligned load instructions run at full speed.
   This matters for the planned SSE/AVX kernels (`docs/sse.md`) and for BLAS (`cblas_sgemm` is
   already required by CMake).
3. **Cache lines.** A vector load that straddles two lines costs two fetches. Starting every
   tensor on a line boundary avoids this at tensor starts.

The alignment is a single global constant rather than a per-call parameter. The design doc's
draft signature was `qwen_arena_alloc(arena, size, align)`, but the implementation simplified
it to "always the strongest alignment", which costs ≤ 63 bytes per allocation. Across the ~292
allocations made at load time that is under 18 KiB in the worst case, a negligible amount.

### 3.6 Marks and rollback (`qwen_arena_mark`, `qwen_arena_reset_to`)

A mark is simply a saved `offset`. `reset_to(mark)` moves the bump pointer back, which logically
frees everything allocated since the mark in O(1). This is the arena's only form of
deallocation, and the code uses it for **transactional rollback on error**:

```c
const size_t entry_mark = qwen_arena_mark(arena);
#define FAIL_RESET(code, ...) do { \
        qwen_arena_reset_to(arena, entry_mark); \
        QWEN_FAIL((code), __VA_ARGS__); } while (0)
...
#undef FAIL_RESET
```

Both `qwen_safetensors_read_metadata()` (`src/qwen_utils.h:758-761`) and `qwen_model_load()`
(`src/qwen.c:53-56`) use this pattern. If either fails partway through, the arena returns to the
state it was in on entry, so the function is **all-or-nothing** in terms of arena usage. The
macro is `#undef`'d at the end of each function so that it stays local.

Points to note:
- `reset_to` does **not** zero the reclaimed bytes. Memory that is handed out again after a
  rollback holds stale data, not zeros. Only memory that has never been touched since `mmap` is
  guaranteed zero.
- `reset_to` does **not** lower `peak`. That is intentional, because `peak` records the
  high-water mark across the arena's life.
- Following the "programmer error vs runtime error" split in `docs/API_design.md`, a bad mark
  (`mark > offset`) or a `NULL` arena is treated as a bug. `reset_to` prints to `stderr` and calls
  `exit(EXIT_FAILURE)` instead of returning a code. `qwen_arena_mark` uses `assert(arena)`.

### 3.7 Destruction (`qwen_arena_destroy`, `src/qwen_utils.h:508-521`)

It calls `munmap(base, capacity)` and then sets `base = nullptr` and `offset = peak = capacity = 0`.
Because `base` is reset, a second `destroy` is caught (`"not initialized or already destroyed"`)
and does not double-unmap. This one call releases every weight, the tensor table and the layer
array at once. Nothing is freed individually.

---

```
QWEN_ARENA (2 GiB virtual, 64-B aligned blocks, low → high address)
┌──────────────┬──────────────┬───────────────┬───────────────────────────────┬────────────┬──────────┐
│ tensor table │ QWEN_LAYER×24│ embed_tokens  │ layer 0 … layer 23 (12 each)  │ final_norm │ unused   │
│ 13,920 B     │ 2,304 B      │ 519.3 MiB     │ 24 × 56.9 MiB = 1,365 MiB     │ 3,584 B    │ ~163 MiB │
└──────────────┴──────────────┴───────────────┴───────────────────────────────┴────────────┴──────────┘
  ^ metadata (Describe)        ^ QWEN model views point into this whole region (Materialize)
```

The layout matches the ASCII diagram in `src/qwen.c:62-69`. Weights end at about
**1,976,150,000 bytes (≈ 1.8405 GiB)** of the 2 GiB reserved, leaving about **163 MiB** of
headroom. That is unreserved virtual space and costs no physical RAM. `main.c` prints
`ARENA.offset / MiB` after loading as a quick check.

Within each layer, the tensors are laid out in the order `attn_norm, wq, bq, wk, bk, wv, bv, wo,
ffn_norm, w_gate, w_up, w_down`. That is the order in which the forward pass will read them, not
the file's alphabetical order. Weights a layer uses together are therefore contiguous in memory.

---

## 15. Summary

- **One allocator, two mappings, zero `malloc`.** An `mmap`-backed bump arena holds everything the
  engine owns. A read-only `mmap` of the safetensors file provides the source bytes.
- **Allocation is O(1), cache-line aligned (64 B Linux / 128 B Apple), overflow-checked, and only
  committed on success.**
- **Deallocation is bulk.** There are marks for transactional rollback (`FAIL_RESET`) and one
  `munmap` at teardown. Nothing is freed individually.
- **Describe → Bind → Materialize** splits loading into zero-copy metadata (borrowing the file),
  pointer binding (non-owning `QWEN`/`QWEN_LAYER` views), and a single streaming bf16→f32 pass into
  the arena.
- **The layout is deliberate:** tensors are contiguous and in forward-pass order, about 1.84 GiB in
  a 2 GiB reservation, with tied embeddings so that `lm_head` takes no space.
- **Correctness is verified** bit for bit against PyTorch through a zero-copy ctypes view of the
  arena.
- The main gaps are validation in the binding step, the file-sized stack VLA, and planning
  separate arenas for the KV cache and scratch buffers as Phase 2 begins.

## Comparison with llama.cpp

**Similarities**

- **Up-front pools, not per-tensor heap calls.** A `ggml_context` is itself a linear allocator over a fixed buffer: tensor headers are bumped into it, and the context is freed all at once.
- **The model file is `mmap`ed.** Both projects map the weight file instead of `read()`ing it.
- **Aligned tensor data.** ggml backend buffers also align every tensor.
- **Measuring before sizing.** ggml's graph allocator can run a measure pass to find the worst-case compute buffer. `peak` plays the same role here.

**Differences**

| | `qwen` | llama.cpp |
|---|---|---|
| Weights | Copied out of the mapping and widened to f32 | Used **in place** from the mapped GGUF file (zero-copy), kept quantized and dequantized inside kernels |
| Pools | One arena for metadata and weights | Separate buffers: a `no_alloc` metadata context, weight buffers, a KV cache buffer and a compute buffer |
| Activations | Not yet allocated | `ggml_gallocr` analyses tensor lifetimes across the compute graph and reuses memory for intermediates |
| Devices | CPU only | Backend buffers (CPU, CUDA, Metal, Vulkan…), with layers split across devices |
| Failure cleanup | Mark/reset rollback | Free the context or buffer |

The trade-off: widening to f32 keeps the kernels simple, but costs memory. llama.cpp holds the same model in about 1 GB (bf16) or less when quantized, while `qwen` needs about 2 GB.
