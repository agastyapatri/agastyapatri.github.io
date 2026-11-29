+++
date        = '2026-11-29T10:30:00+05:30'
draft       = true
title       = "Stratagems of Memory Management"
tags        = ["C", "LLMs", "performance"] 
project     = 'qwen-c'
+++
A summary of how the `qwen` inference engine (a from-scratch C23 implementation of
`Qwen2.5-0.5B`) acquires, lays out, uses and releases memory. It is based on these files:

| File | Role in memory management |
| ---- | ------------------------- |
| `src/qwen_utils.h` | The core of it. Types, alignment constants, the arena allocator, safetensors `mmap` I/O, and the JSON header parser. stb-style: the implementation is compiled only where `QWEN_UTILS_IMPLEMENTATION` is defined. |
| `src/qwen.h` | Model config constants, the `QWEN` and `QWEN_LAYER` structs, which are all non-owning `f32*` views into the arena. |
| `src/qwen.c` | `qwen_model_init()` and `qwen_model_load()`, the bf16 to f32 materialisation step. |
| `src/jsmn.h` | Third-party JSON tokenizer that does no allocation. The caller provides the token buffer. |
| `main.c` | Program lifetime: arena init, file map, metadata parse, model load, teardown. |
| `src/utils.c` | An **older, stale** copy of the arena and argparse code. It is commented out of `CMakeLists.txt` (see §12). |
| `reference/qwen_py.c` | A ctypes wrapper that holds the same resources in file-scope statics so Python can load and free them. |
| `reference/check_model_load.py` | Benchmarks `qwen_model_load()` against PyTorch/HF and checks that every tensor matches bit for bit. |
| `reference/qwen2.5-0.5B.py` | Dumps PyTorch hidden states for the future correctness harness. |
| `README.md`, `docs/*.md` | The design intent: arena rationale, `mmap` primer, the error-code API philosophy, the Describe/Bind/Materialize loading pipeline. |

Numbers quoted below were measured against the actual `src/assets/model.safetensors`
(988,097,824 bytes, 290 tensors, 494,032,768 parameters).

---

## 1. The strategy in one paragraph

`qwen` does not call `malloc`/`free` anywhere in the engine. All long-lived memory comes from
**one large anonymous `mmap` region** that a **bump (arena) allocator** manages. The model file
is **memory-mapped read-only** and is never copied wholesale. A small tensor descriptor table
(the "Describe" step) holds pointers *into* that file mapping. The "Materialize" step then
converts each bf16 tensor from the mapping into a freshly bumped, 64-byte-aligned `f32` buffer
in the arena. Individual allocations are never freed. A failed multi-step operation rolls the
arena back to a saved **mark**, and at shutdown the whole arena goes back to the OS with a single
`munmap`. The only other memory is stack memory: small fixed-size buffers and one VLA of JSON
tokens.

---

## 2. Memory sources: where every byte comes from

| Source | Created by | Freed by | Contents | Size (measured) |
| ------ | ---------- | -------- | -------- | --------------- |
| Anonymous `mmap` (arena) | `qwen_arena_init()` | `qwen_arena_destroy()` | Tensor descriptors, layer table, all f32 weights | 2 GiB reserved, ~1.84 GiB used |
| File-backed `mmap` | `qwen_safetensors_open()` | `qwen_safetensors_close()` | The raw `model.safetensors` (header + bf16 data) | 942 MiB (988,097,824 B) |
| Stack VLA | `qwen_safetensors_read_metadata()` | function return | `jsmntok_t tokens[num_tokens]` | 3,364 tokens × 16 B = 53,824 B |
| Stack fixed buffers | `qwen_model_load()` etc. | scope exit | `char input_layernorm_weight[64]`, `jsmn_parser`, locals | bytes |
| Static storage | compile time | never | `constexpr` config (`HIDDEN_SIZE`, `VOCAB_SIZE`, …), CLI option table | bytes |
| `argv` | the OS | process exit | CLI string values. `QWEN_CLI_CONFIG.input` *borrows* `argv[i]` and does not copy it | ≤ 256 chars (checked) |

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

| Function | Returns | Can fail at runtime? | Behaviour |
| -------- | ------- | -------------------- | --------- |
| `qwen_arena_init(arena, capacity)` | `QWEN_STATUS` | Yes: `sysconf`/`mmap` failure, overflow | Reserves the pool |
| `qwen_arena_alloc_f32(arena, &out, n)` | `QWEN_STATUS` | Yes: arena full, overflow | Typed bump for `n` floats |
| `qwen_arena_alloc_u8(arena, &out, n)` | `QWEN_STATUS` | Yes: arena full, overflow | Typed bump for `n` bytes. Also used for struct arrays via a cast |
| `arena_alloc_bytes(...)` (static, private) | `QWEN_STATUS` | Yes | The real allocator that both typed wrappers call |
| `qwen_arena_mark(arena)` | `size_t` | No | Returns the current `offset` |
| `qwen_arena_reset_to(arena, mark)` | `void` | No. Misuse calls `exit()` | Rolls `offset` back to `mark` |
| `qwen_arena_destroy(arena)` | `QWEN_STATUS` | Yes, in principle: `munmap` | Unmaps the pool and zeroes the struct |

Every fallible function is marked `[[nodiscard]]`, so the compiler flags a status that is ignored.

### 3.3 Initialisation (`qwen_arena_init`, `src/qwen_utils.h:469-499`)

1. Rejects a `NULL` arena or `capacity == 0`.
2. Queries the page size with `sysconf(_SC_PAGESIZE)` and checks for failure via `errno`.
3. Guards against overflow while rounding up: `capacity > SIZE_MAX - (page - 1)` →
   `QWEN_SIZE_OVERFLOW_ERROR`.
4. Rounds up to a page multiple: `size = (capacity + page - 1) & ~(page - 1)`.
5. `mmap(nullptr, size, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`.
6. Reports `MAP_FAILED` as `QWEN_ALLOC_ERROR` with `strerror(errno)`.
7. `assert(((uintptr_t)p % MEMORY_ALIGNMENT) == 0)`, which holds trivially because pages are
   4 KiB / 16 KiB.
8. Sets `offset = peak = 0` and `capacity = size`, the *rounded* size.

Why `mmap` instead of `malloc` (`docs/memory_management.md`):
- **Page alignment is guaranteed**, so the base already satisfies the largest alignment the
  arena will ever hand out. After that, aligning the *offset* is enough.
- **Lazy commit.** 2 GiB of *virtual* address space is reserved, but physical pages are only
  supplied on first touch (page fault → zero-filled page). An unused tail costs nothing.
- **Zeroed for free.** Anonymous pages arrive zero-filled.
- **Returned to the OS immediately** on `munmap`, unlike `free`, which may keep memory in the
  process heap.

A commented-out `madvise(p, size, MADV_HUGEPAGE)` (`src/qwen_utils.h:484-487`) shows that
2 MiB transparent huge pages were considered as a way to reduce TLB pressure on the ~1.8 GiB of
weights. It is not enabled yet.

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

## 4. The memory-mapped model file

### 4.1 Opening (`qwen_safetensors_open`, `src/qwen_utils.h:609-660`)

1. Validates the arguments and requires a `.safetensors` extension.
2. `open(path, O_RDONLY)` → `fstat` for the size → rejects empty files.
3. `mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0)`.
4. **Closes the fd straight away.** The mapping stays valid without the descriptor.
5. Returns `const u8* file_data` and `size_t file_size` to the caller, who now owns the mapping.

Every error path after `open` calls `close(fd)`, so descriptors do not leak.

The mapping is `PROT_READ` and `const`-qualified all the way down (`const u8*`,
`const u16* src`). The engine never writes to the file's pages, so no copy-on-write ever
happens and the pages stay shared with the OS page cache.

### 4.2 Why `mmap` instead of `fread` (`docs/safetensors.md`)

- **No copy and no allocation for the raw file.** Each tensor is just a pointer into the mapping.
- **Lazy paging.** The kernel reads the bytes from disk only when they are first touched. In
  practice the materialise loop touches the file exactly once, sequentially.
- The file pages live in the kernel page cache. They are clean and file-backed, so the kernel can
  evict them under memory pressure without writing them to swap.

### 4.3 Closing (`qwen_safetensors_close`, `src/qwen_utils.h:666-681`)

`munmap((void*)file_data, file_size)`. The `const` is cast away only for the syscall.

---

## 5. Describe: the tensor descriptor table

### 5.1 The descriptor

```c
typedef struct {
    const char* name;        // points INTO the mmaped JSON, not a copy
    i32 name_len;            // JSON strings are not NUL-terminated
    i32 ndim;                // 1 or 2
    u64 shape[2];            // [dim0, 1] for rank-1 tensors
    const u8* data_offset;   // base + 8 + N + data_offsets[0]
    size_t nbytes;           // data_offsets[1] - data_offsets[0]
} QWEN_TENSOR_DESC;          // 48 bytes on LP64

typedef struct { i32 num_tensors; QWEN_TENSOR_DESC* tensors; } QWEN_MODEL_METADATA;
```
(`src/qwen_utils.h:267-280`)

This is a **zero-copy, borrowing** design. `name` and `data_offset` are pointers into the file
mapping. No string is duplicated and no tensor byte is copied in this step. The README says it
directly: "No model knowledge and no allocation of weight memory."

### 5.2 Parsing (`qwen_safetensors_read_metadata`, `src/qwen_utils.h:726-878`)

1. Reads the header length `N` with `memcpy(&N, base, 8)`. This avoids an unaligned or
   type-punned `u64` load, and relies on the file being little-endian, which both target ISAs are.
2. Checks `size >= 8` and `N < size - 8` before touching the JSON.
3. **Runs jsmn twice.** The first call passes `tokens = nullptr` and only counts tokens. The
   second fills a buffer of exactly that size. This is jsmn's standard pattern for avoiding
   allocation.
4. The token buffer is a **stack VLA**: `jsmntok_t tokens[num_tokens];`. For this model that is
   3,364 tokens × 16 bytes = **53,824 bytes of stack**, freed automatically on return.
5. Takes `entry_mark`, then allocates the descriptor array in the arena:
   `qwen_arena_alloc_u8(arena, (u8**)&_tensors, NUM_TENSORS * sizeof(QWEN_TENSOR_DESC))`,
   which is 290 × 48 = **13,920 bytes**. Using the byte allocator for a struct array is safe
   because the 64-byte alignment exceeds any struct's alignment requirement.
6. Walks the tokens, skips `__metadata__`, and for every `"model.*"` key reads the shape and
   offsets with `tok_u64`. It then validates:
   - the offsets lie inside the file (`end >= begin`, `end <= size`), after rebasing by `8 + N`;
   - `nbytes == 2 * shape0 * shape1`, which matches bf16 at 2 bytes per element;
   - the tensor count matches the number of top-level keys.
   Any failure calls `FAIL_RESET`, which gives the descriptor array back to the arena.
7. Publishes `metadata->tensors` and `num_tensors` only after full success.

### 5.3 Lifetime coupling

Because descriptors borrow from the file mapping, **the metadata table is only valid while the
safetensors file is mapped.** `main.c` respects this: the file stays mapped until after
`qwen_model_load()`. The table itself lives in the arena, so it survives until
`qwen_arena_destroy()`. After `qwen_safetensors_close()` its `name` and `data_offset` fields
dangle. Nothing reads them at that point, but nothing enforces the ordering either.

---

## 6. Bind + Materialize: loading the weights (`src/qwen.c`)

### 6.1 Model structs are non-owning views

```c
typedef struct { f32 *attn_norm, *wq, *bq, *wk, *bk, *wv, *bv, *wo,
                 *ffn_norm, *w_gate, *w_up, *w_down; } QWEN_LAYER;   // 96 bytes
typedef struct QWEN { f32* embed; f32* final_norm; QWEN_LAYER* layers; /* + config scalars */ } QWEN;
```
(`src/qwen.h:53-98`)

`QWEN` owns nothing. Every pointer in it points into the arena, and the arena owns all the
storage. `qwen_model_init()` fills in the config scalars from the `constexpr` constants and sets
all three pointers to `nullptr`, so an unloaded model is easy to detect. `QWEN` itself is a stack
value in `main.c`.

### 6.2 The load sequence (`qwen_model_load`, `src/qwen.c:45-211`)

1. Takes `entry_mark` and defines `FAIL_RESET`.
2. **Layer table**: `qwen_arena_alloc_u8(arena, &layers, 24 * sizeof(QWEN_LAYER))`, which is
   2,304 bytes.
3. **Embedding**: tensor 0 (`model.embed_tokens.weight`, `[151936, 896]`) →
   `qwen_arena_alloc_f32(..., nbytes/2)` → convert. That is **544,538,624 bytes (519.3 MiB)**,
   the single largest allocation.
4. **For each of 24 layers**: build the expected name
   `"model.layers.%d.input_layernorm.weight"` in a 64-byte stack buffer and scan the table for
   it with `memcmp` (names are not NUL-terminated). The 11 tensors after it are taken by fixed
   offsets `j+1 … j+11`, which relies on safetensors' alphabetical key order (`input_layernorm`,
   `mlp.down`, `mlp.gate`, `mlp.up`, `post_attention_layernorm`, `self_attn.k.bias`, …). A bounds
   check `j + 11 >= num_tensors - 1` guards the index arithmetic. Twelve
   `qwen_arena_alloc_f32` + `load_weights_in_f32_buf` pairs follow, at **~56.9 MiB per layer**.
5. **Final norm**: the last tensor (`model.norm.weight`), 896 floats.
6. **Publishes** `model->layers`, `model->embed` and `model->final_norm` only at the end, so a
   failed load never leaves the model half-wired.

The name search is needed because alphabetical order puts the layers in the sequence
0, 1, 10, 11, …, 19, 2, 20, …. A search over 24 × 290 entries runs once at startup, which is
negligible (`docs/safetensors.md`: "A linear scan with `strcmp` is fine").

`lm_head` is never allocated. `TIE_WORD_EMBEDDINGS = true`, so the output projection will reuse
`model->embed`, which saves another 519 MiB.

### 6.3 bf16 → f32 conversion

```c
static inline f32 bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    f32 f; memcpy(&f, &bits, 4);      // well-defined type pun
    return f;
}
static inline void load_weights_in_f32_buf(QWEN_TENSOR_DESC* t, f32* buf) {
    const u16* src = (const u16*)t->data_offset;
    for (size_t i = 0; i < t->nbytes / 2; i++) buf[i] = bf16_to_f32(src[i]);
}
```

- **Exact.** bf16 is the top half of an f32, so the conversion loses nothing.
  `check_model_load.py` depends on this and requires `np.array_equal` against PyTorch's `.float()`.
- **Streaming.** It is one sequential read pass over the file mapping and one sequential write
  pass into the arena. This is a good access pattern for kernel readahead and the hardware
  prefetcher.
- The arena pages are first touched here, so this loop is where the 1.84 GiB of physical memory
  actually gets committed (page faults on anonymous memory).
- `src` is read as `const u16*`, which needs 2-byte alignment. It holds because the safetensors
  header is padded so that `8 + N` is a multiple of 8 (here `N = 32,280`), and all `data_offsets`
  are even. The code does not check this explicitly.

### 6.4 Arena layout after load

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

## 7. Lifetimes and ownership, end to end (`main.c`)

```
main()
 ├─ QWEN_CLI_CONFIG config     (stack; .input borrows argv)
 ├─ QWEN_ARENA ARENA            (stack struct) ──► qwen_arena_init(2 GiB)        [anon mmap]
 ├─ safetensor_data             ──► qwen_safetensors_open()                       [file mmap]
 ├─ QWEN_MODEL_METADATA         ──► read_metadata(): table in ARENA, borrows file mapping
 ├─ QWEN model                  (stack struct) ──► model_init(), model_load(): weights in ARENA
 │        … forward pass (Phase 2) …
 ├─ qwen_safetensors_close()    file mapping gone  → metadata now dangling (unused)
 └─ qwen_arena_destroy()        all weights + table + layers gone at once
```

Ownership rules:
- **The arena owns** all weights, the layer table and the descriptor table.
- **The caller of `qwen_safetensors_open` owns** the file mapping.
- **`QWEN` and `QWEN_MODEL_METADATA` own nothing.** They are views.
- There is exactly one release call per acquisition: `mmap` ↔ `munmap` twice. No
  per-object destructors exist.

Peak resident memory while loading is roughly **1.84 GiB of arena + up to 942 MiB of file
page cache**, because both mappings are live at the same time. Once loading finishes, the file
mapping is no longer needed for computation. Closing it immediately after `qwen_model_load()`,
rather than at exit, would let the kernel drop those pages sooner.

---

## 8. Error handling as part of memory safety

`docs/API_design.md` splits failures into two classes:

| Class | Example | Mechanism |
| ----- | ------- | --------- |
| Runtime (can happen with correct code) | `mmap` refused, arena full, bad file | `QWEN_STATUS` return code |
| Programmer error (a bug) | `NULL` arena, `mark > offset`, use after destroy | `assert` / `exit` |

Supporting machinery in `src/qwen_utils.h`:
- `QWEN_FAIL(code, fmt, ...)` prints `file:line func():` plus a message and **returns** `code`.
  Because it returns, it can only be used in functions that return `QWEN_STATUS` (or `int`, as in
  `main`).
- Memory-specific codes: `QWEN_ALLOC_ERROR`, `QWEN_ARENA_FULL_ERROR`,
  `QWEN_ARENA_INVALID_MARK_ERROR`, `QWEN_SIZE_OVERFLOW_ERROR`, `QWEN_MMAP_ERROR`,
  `QWEN_NULLPTR_ERROR`, `QWEN_BOUNDS_ERROR`.
- `[[nodiscard]]` on every allocating or freeing function.
- `FAIL_RESET` (§3.6) makes multi-allocation functions transactional.

The docs argue that, for this engine, running out of arena space is a **sizing bug**, not
something to recover from at runtime. It should produce a clear, located error message rather
than the "malloc returned NULL, crashed somewhere else later" failure mode.

In `main.c`, a failure after `qwen_arena_init` returns from `main` without unmapping anything.
That is harmless, because process exit releases all mappings. The final
`status = qwen_arena_destroy(&ARENA);` result is assigned but never checked.

---

## 9. Stack usage

| Location | Object | Size |
| -------- | ------ | ---- |
| `read_metadata` | `jsmntok_t tokens[num_tokens]` (VLA) | 53,824 B for this model |
| `read_metadata` | `jsmn_parser` (3 ints), `tensor_shapes[4]` | < 64 B |
| `model_load` | `char input_layernorm_weight[64]`, 12 local `f32*` | < 200 B |
| `main` | `QWEN_ARENA`, `QWEN`, `QWEN_CLI_CONFIG`, `QWEN_OPTION[6]` | < 1 KiB |

The VLA is the only stack allocation whose size comes from data. `num_tokens` is read from the
file, so an adversarial or corrupted header could request a very large VLA and overflow the stack
(~8 MiB default) before any check runs. Swapping the VLA for an arena scratch allocation bracketed
by `mark` / `reset_to` would make it bounded and recoverable (§13).

---

## 10. CLI memory

`QWEN_ARGPARSE` (`src/qwen_utils.h:338-465`) allocates nothing. It writes parsed values directly
through each option's `void* target`. String options store **a pointer to `argv[i]`**, which is
valid for the whole program, after checking that `strlen ≤ QWEN_INPUT_LENGTH (256)`. Argument
names are capped at `QWEN_ARG_MAX_LENGTH (16)`. Numeric conversions check range (`ERANGE`, i32
bounds, NaN/Inf, negative) before narrowing, so no out-of-range value reaches a config field.

---

## 11. Python reference tooling and memory

### 11.1 `reference/qwen_py.c`

This file exposes the C loader to Python through `ctypes`:
- All resources are **file-scope statics** (`arena`, `file_data`, `file_size`, `metadata`,
  `model`), so they persist between Python calls.
- `qwen_py_load(path)` repeats `main.c`'s acquisition sequence and returns elapsed seconds, or
  `-1` on failure.
- `qwen_py_free()` releases resources **conditionally** (`if(file_data)`, `if(arena.base)`), so it
  is safe to call after a partial failure. It then `memset`s `model` and `metadata` to zero so
  that no dangling views remain.
- `qwen_py_get(name)` returns a borrowed `const f32*` straight into the arena. Python wraps it
  with `np.ctypeslib.as_array` **without copying**, so the NumPy view is only valid until
  `qwen_py_free()`. `check_model_load.py` uses it correctly, finishing every comparison before it
  frees.

### 11.2 `reference/check_model_load.py`

- It times three loaders: `qwen_model_load` (C), `safetensors.load_file` + `.float()`, and HF
  `from_pretrained(dtype=float32)`. Each run frees its memory (`lib.qwen_py_free()` / `del`)
  before the next, so the runs do not stack up RSS.
- It checks that every one of the 290 tensors is **bit-identical**. That confirms the arena
  layout, the pointer binding and the bf16 conversion together.

### 11.3 `reference/qwen2.5-0.5B.py`

This script runs PyTorch on CPU under `torch.no_grad()` (so no autograd buffers are kept) and
saves per-layer hidden states for the planned comparison harness. It has no bearing on the C
memory design, beyond fixing the **fp32** precision target that the arena layout is sized for.

---

## 12. The stale `src/utils.c`

`src/utils.c` holds an earlier version of the arena and argparse code. `CMakeLists.txt` has
`# src/utils.c` commented out, so it is not built. Differences from the live header:
- `qwen_arena_reset_to` returns `QWEN_STATUS` (the header declares `void`).
- It has a `qwen_arena_reclaim(arena, size)` "pop the last N bytes" function that no longer exists.
- Its full-arena check `aligned_offset + size > capacity` could overflow; the live version does
  not have that problem.
- It references `QWEN_SIZE_OVERFLOW`, which is undefined (the enum is `QWEN_SIZE_OVERFLOW_ERROR`).
- It has no `qwen_arena_alloc_u8`.

It would not compile against the current header and could mislead readers. Deleting it, or moving
it to `reference/`, is worth considering.

---

## 13. Observations, risks and suggestions

These are listed roughly in order of importance. None of them affect the current, verified load
path for this model file.

1. **A missing layer is silently skipped.** If `"model.layers.%d.input_layernorm.weight"` is not
   found, the inner loop ends without an error and `layers[i]` keeps whatever bytes are in the
   arena: zeros on a fresh mapping, or stale data after a `reset_to`. A
   `found` flag with `FAIL_RESET` when it is unset would close this gap.
2. **Positional binding (`j+1 … j+11`) checks only the first name in each block.** A file with a
   different key order or an extra tensor would bind the wrong weights without any error. Checking
   each name, or each shape against `HIDDEN_SIZE`/`INTERMEDIATE_SIZE`, would be cheap.
3. **The embedding and final norm are taken by position** (`tensors[0]`, `tensors[num_tensors-1]`).
   This is correct for this file because keys are sorted alphabetically, but it is not validated.
4. **The VLA token buffer's size comes from the file** (§9). Moving it to the arena would make it
   bounded.
5. **The metadata dangles after `qwen_safetensors_close`** (§5.3). Clearing `metadata` in the
   close path, or documenting the ordering in `qwen_utils.h`, would make the contract explicit.
6. **The arena-full status is flattened.** `read_metadata` turns any allocation failure into
   `QWEN_ALLOC_ERROR`, which hides the more specific `QWEN_ARENA_FULL_ERROR`.
7. **`tok_u64` and `2*shape0*shape1` have no overflow checks.** A crafted header could wrap the
   arithmetic and pass the byte-count check.
8. **The file mapping is held for the entire run.** Closing it, or calling
   `madvise(MADV_DONTNEED)` on it, right after load would cut peak RSS by up to ~942 MiB.
   `MADV_SEQUENTIAL` before the conversion loop could also improve readahead.
9. **Huge pages are disabled.** Turning on the commented `MADV_HUGEPAGE` would mean ~950 2 MiB
   pages for the weights instead of ~480 k 4 KiB pages, and fewer TLB misses during matmuls.
10. **The docs and the code disagree in a few places.** `docs/memory_management.md` shows
    `qwen_arena_alloc(size, align)` and says `destroy` returns `void`. The implementation uses a
    fixed alignment, typed wrappers, and a `QWEN_STATUS` `destroy`.

---

## 14. Looking ahead: Phase 2/3 memory needs

The plan in `docs/phase1.md` and `README.md` adds a run state with **"activation scratch buffers
allocated once up front"** and a **KV cache with layout `[layer][kv_head][pos][head_dim]`**. With
this model's config (24 layers, 2 KV heads, `head_dim = 896/14 = 64`, f32):

| Buffer | Formula | Size |
| ------ | ------- | ---- |
| KV cache per token | 24 × 2 × 64 × 2 (K+V) × 4 B | 24 KiB |
| KV cache at 2,048 tokens | | 48 MiB |
| KV cache at 32,768 tokens (`MAX_POSITION_EMBEDDINGS`) | | 768 MiB |
| Logits per token | 151,936 × 4 B | 594 KiB |
| MLP hidden per token | 2 × 4,864 × 4 B | 38 KiB |

The single 2 GiB arena has only ~163 MiB left after the weights. That covers a short-context KV
cache and the scratch buffers, but not the full 32 k context. The existing primitives point to a
natural extension:
- a **weights arena**, sized from `peak` (≈ 1.84 GiB) and written once;
- a **KV-cache arena**, sized from the user's `max_seq_len`. Running out here is a genuine
  runtime error, which is exactly the example `docs/API_design.md` gives;
- a **scratch arena** for per-step activations, reused each token through
  `mark` → compute → `reset_to(mark)`. That gives zero allocation in the decode loop.

Because `mmap` reserves lazily, generous capacities cost nothing until they are touched. The
`peak` field exists so that each arena can later be sized from measured usage rather than
guesswork. Phase 3 quantization would shrink the weights arena itself, for example int8 weights
at ~0.46 GiB, without changing the allocator.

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
