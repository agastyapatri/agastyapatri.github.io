+++
date        = '2026-12-12T10:30:00+05:30'
draft       = false
title       = "Memory management for an LLM Inference Engine"
description = "_A summary of how [`qwen.c`](https://github.com/agastyapatri/qwen.c) acquires, lays out, uses and releases memory_"
tags        = ["systems", "llm-inference", "c", "memory"]
project     = 'qwen-c'
part        = 3
+++

<!-- How do inference engines like llama.cpp manage their memory? -->
<!---->
<!-- LLM inference engines move around large amounts of data through dozens of transformer layers to generate a token. They create thousands of intermediate tensors requiring arbitrary lifetimes. Using the C standard library's `malloc()` and `free()` everywhere quickly becomes untenable with allocation overhead in tight loops, poor memory alignment and risks of memory fragmentation. Not to mention the risks of severe memory leaks if my memory management discipline falls short. -->
<!---->
<!-- In my inference engine for Qwen2.5-0.5B, I've implemented an arena allocator backed by the POSIX mmap() syscall. A single large contiguous pool of memory gets allocated at program startup, and malloc's complexity gets traded in for a single bump of an offset. Each request from my allocator returns a cache-line aligned address: 64 bytes on x86-64, 128 on Apple silicon.  -->
<!---->
<!-- Here's my deep dive into arena allocators, mmap(), and how my allocator compares to a production allocator like llama.cpp -->
<!-- // add a MANIM gif animation of an arena allocation -->

LLM inference - at least the way I've envisioned it for `qwen.c` - requires large amounts of memory with an arbitrary lifetime. The standard practice in C is some sort of Dynamic Memory Allocation. An earlier, less educated version of me would have tried to `malloc` a bunch of nodes for the computational graph of the model, and would have had to traverse the graph, recursively freeing every node. Any inevitable bug on my part would lead to a memory leak that would compound from one token to the next. Not to mention, the risks of dangling pointers, use-after-frees, killing cache locality, memory fragmentation and bottlenecking. [A tale as old as time](https://agastyapatri.com/writing/microgpt-c/#looking-ahead). 

This post discusses how [`qwen.c`](https://github.com/agastyapatri/qwen.c) handles its memory, and how it compares to `llama.cpp`.

##  1. Arena Allocators
Arena allocators are a [strategy of managing memory](https://en.wikipedia.org/wiki/Region-based_memory_management) where a large contiguous chunk of memory is allocated up-front. Objects that require dynamic memory allocation derive their memory from the arena, and the entire pool of memory is deallocated at once when the memory is no longer required; in this case at the end of the program itself. The memory is available as a single contiguous chunk, paired with an offset which tracks exactly how much memory is in use at a given point. Allocating memory for a new object is as simple as handing out the pointer at the offset and incrementing it by the size of the object. If the most recently allocated object needs to go out of scope, the offset is rolled back to where it was before that allocation, and the object's memory becomes available to be overwritten by the next allocation{{<sidenote>}}A tiny downside is that individual objects cannot be deallocated from memory, they must be set to `nullptr` to avoid dangling pointers{{</sidenote>}}.

![A schematic of an arena allocator](/diagrams/arena_allocator_schematic.svg)
`llama.cpp`'s tensor library, `ggml`, is built around the same idea. A `ggml_context` is [created once over a fixed buffer](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h), each new tensor is carved off the end of it, and `ggml_free()` releases them all at once. For the intermediate tensors of a forward pass, its [graph allocator](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-alloc.h) (`ggml_gallocr`) goes a step further: it sizes one compute buffer up front and reuses the memory of tensors that are no longer needed.


### Why bother with this approach?
-   **Faster allocation (pointer bumping)**: Allocating from an arena usually just increments a pointer rather than searching free lists, taking locks, or running complex bookkeeping logic. Bump allocation takes a handful of CPU cycles: an add, a mask and a compare. Even `malloc()`'s fast path takes several times that, and its slow path is far worse.

-   **Better [cache locality](https://en.wikipedia.org/wiki/Locality_of_reference)**: CPUs fetch memory one cache line at a time: 64 bytes on x86 and 128 bytes on Apple silicon. An arena places objects next to each other in allocation order, with no per-allocation headers between them, instead of scattering them across whatever free blocks the allocator finds. Objects that are allocated together and used together then share cache lines and sit on fewer pages, which raises the cache hit rate and helps the hardware prefetcher.

-   **Instant Cleanup**: The whole arena can be discarded at once instead of calling `free()` hundreds or thousands of times. That brings the deallocation down to a single `munmap()` call, instead of the [$O(V + E)$ of graph traversal](https://en.wikipedia.org/wiki/Graph_traversal). (Strictly speaking, the kernel still has to tear down every page that was touched, but that's one tight loop in the kernel instead of thousands of calls to `free()`.)

-   **Simpler lifetimes and fewer bugs**: Grouping objects like intermediate tensors in an arena cuts down on tracking individual free() calls and reduces the chance of leaks or double-frees for that memory.

-   **Less fragmentation**: One big block up front means small allocations aren't scattered across the heap, and the allocator never has to go back to the OS mid-inference.


##  2.  A bit of background: Virtual Memory and Memory Mapping
The OS converts a C executable into an active process at runtime, setting up a dedicated [**virtual address space (VAS)**](https://en.wikipedia.org/wiki/Virtual_memory) of private memory addresses that the process actually interacts with. If you've printed out the memory address stored in a pointer, you've read the hex code of an address in the *VAS, not physical memory*. The stack, heap, data segments, all live inside the VAS of the program. 

It is the CPU's job to actually translate the addresses in virtual memory to those in physical memory, using tables that the OS kernel sets up, one page (usually 4KiB) at a time.{{<sidenote>}}This is done by a dedicated component in the CPU called the Memory Management Unit, in conjunction with a data structure called the Page Table. A discussion on MMUs, TLBs, and Page Tables would be a detour for now.{{</sidenote>}} 

![The MMU maps a process's contiguous virtual pages onto scattered frames of physical RAM; untouched pages use no 
RAM](/diagrams/virtual_memory.svg)     

### What does [`mmap()`](https://man7.org/linux/man-pages/man2/mmap.2.html) do?
`mmap()` is a POSIX system call which asks the kernel to map a range in the process VAS either to a file/device (file backed mapping) or directly to zero-filled RAM (anonymous mapping). `mmap()` itself only records the new range in the kernel's bookkeeping for the process; no physical memory is handed out yet. The actual VAS -> physical memory mappings live in a per-process data structure called the page table, which the kernel fills in lazily as pages are accessed.
Here is what a `mmap` call looks like for requesting zero-initialized memory:
```c
#include <sys/mman.h>
void* p = mmap(
    nullptr,                        // starting address of the mapping
    size,                           // size of the mapped memory in bytes
    PROT_READ | PROT_WRITE,         // allowing read- and write-access for the mapped memory
    MAP_PRIVATE | MAP_ANONYMOUS,    // updates to the mapping are not visible to other processes mapping the same file
    -1, 0                           // file descriptor and offset
);
```
In the above call, `p` would now point at the memory address of a block of `size` bytes, which has been zero initialized. The OS sends memory pages of 4KiB as the program requires it, instead of loading the full block at once.  


Most production libraries in the deep learning milieu already use memory mapping in some form underneath the surface, most likely for I/O of some sort. For instance, [`torch.load(..., mmap=True)`](https://docs.pytorch.org/docs/2.15/generated/torch.load.html) indicates that the file should be mapped rather than loading all the storages into memory. Huggingface's `safetensors` [also relies on memory mapping](https://huggingface.co/docs/safetensors/en/speed#:~:text=The%20library%20works%20by%20memory%20mapping%20the%20file%2C) and avoiding unnecessary copies. 

### Why is [`mmap()`](https://man7.org/linux/man-pages/man2/mmap.2.html) better than [`malloc()`](https://man7.org/linux/man-pages/man3/malloc.3.html) here? 
To be fair to `malloc()`, glibc already falls back to `mmap()` for any request above 128 KiB, so a single 2 GiB `malloc` would be lazy too. Calling `mmap()` directly just makes all of this explicit, and gets me the page alignment for free:

- **Page alignment is guaranteed**. By default, the OS beams memory in 4KiB pages{{<sidenote>}}The default pagesize on Mac is 16KiB. On Linux, one can hint to the kernel to provide larger pages with `madvise`, or explicitly increase the size of the page with `MAP_HUGE_2MB` or `MAP_HUGE_1GB` along with `MAP_HUGETLB` to reduce TLB misses and page faults.{{</sidenote>}}, so the base already satisfies the largest alignment the
  arena will ever hand out. After that, aligning the *offset* is enough.
- **Lazy commit.** 2 GiB of *virtual* address space is reserved, but physical pages are only
  supplied on first touch (page fault → zero-filled page). An unused tail costs nothing.
- **Zeroed for free.** Anonymous pages arrive zero-filled.
- **Returned to the OS immediately** on `munmap`. `free` does this too for large blocks, but small
  allocations can linger in the process heap.

### A note on how the OS provides memory that has been mapped.
I mentioned above that the pages of memory are only supplied on "first touch".
Here is an overview of how that happens{{<sidenote>}}This is for an anonymous mapping, like the arena's. A file backed mapping works much the same way, except the kernel fills the frame with the file's data (read from disk, or found already sitting in the page cache) instead of zeroes.{{</sidenote>}}:
-   The page table is a data structure that maps addresses in the process's VAS to the addresses in physical memory. The program has not used physical memory yet and the page table entries for those virtual memory addresses are empty.
-   When the program needs to read / write to memory addresses within that mapped-but-not-accessed range, the MMU checks the process page table. Finding an empty mapping, a page fault is triggered.
-   The OS kernel catches the page fault, verifies that the address belongs to a valid mapping, and allocates a free physical page frame in RAM (typically 4 KiB). Since the mapping is anonymous, there is no file to read from: the kernel simply zero-fills the frame.
-   The OS updates the page table to link the virtual address to the newly populated physical frame. Execution resumes at the exact instruction that caused the fault, now reading or writing directly in RAM. Every later access to that page goes straight through, without another fault.

##  3. A custom implementation for `qwen.c`
`QWEN_ARENA` is a struct which models a memory arena. It is backed by `mmap()` which maps 2GiB of memory - roughly the amount needed for inference in fp32 - for storing model weights and the scratch buffers of the forward pass. This, of course, is not the most performant way to load model weights, but it'll do for the first phase, where I'm focusing on correctness. `qwen.c` never calls `malloc()` or `free()` for model data. Everything long-lived (the tensor table, the per-layer structs and every weight) lives in one arena.

`QWEN_ARENA`, needs only four fields:

```c
typedef struct {
    u8*    base;      // start of the mmap'd block
    size_t capacity;  // its size, rounded up to whole pages
    size_t offset;    // bytes handed out so far: the next allocation starts here
    size_t peak;      // the highest offset ever reached
} QWEN_ARENA;
```
Let's illustrate exactly how to use an arena allocator for storing arbitrarily sized arrays. Consider a small 4KiB memory arena, which is going to be used to store some fp32 data:
{{< figure src="/diagrams/arena_padded.webp" alt="Arena allocator: init, two f32 allocations, reset_to, destroy" >}}

Let's walk through the above animation step-by-step. 

**1. Creating the arena:** `qwen_arena_init(&arena, 4096)` rounds the requested capacity up to a whole number of pages and makes a single `mmap(...., MAP_PRIVATE | MAP_ANONYMOUS)` call for an anonymous, private block. This is the only time the arena asks the OS for memory. Because the block comes from `mmap()`, `base` is page-aligned and the memory starts out zeroed. `offset` and `peak` both start at 0.
```c
QWEN_STATUS qwen_arena_init(QWEN_ARENA* arena, size_t capacity);
```

**2. Allocation:** To allocate an array of 8 floats (32 bytes), we call `qwen_arena_alloc_f32(&arena, &a, 8)`. The allocator rounds `offset` up to the next multiple of the [desired memory alignment](#a-note-on-memory-alignment), checks that the request fits in the space left, hands back `base + offset`, and moves `offset` past the new block. That is the whole allocation: some arithmetic and a bounds check, with no free lists and no per-allocation headers. `peak` follows `offset` upwards. The interface of the `qwen.c` arena allocator also has the function `qwen_arena_alloc_u8`, which is a 1 byte counterpart to the fp32-typed allocator. 
```c
QWEN_STATUS qwen_arena_alloc_f32(QWEN_ARENA* arena, f32** out, size_t num);
QWEN_STATUS qwen_arena_alloc_u8 (QWEN_ARENA* arena, u8**  out, size_t num);
```


**3. Mark:** `qwen_arena_mark(&arena)` returns the current `offset`. A mark is just a bookmark, an integer indicator of where to rollback the offset to in case of a deallocation. Retrieving one costs nothing. The next allocation, `b`, needs 16 bytes. `offset` is at 32, which isn't a multiple of 64, so the allocator first skips 32 bytes of padding: `b` starts at byte 64, and `offset` and `peak` end at 80.
```c
size_t qwen_arena_mark(const QWEN_ARENA* arena);
```

**4. Roll back / Deallocation:** `qwen_arena_reset_to(&arena, mark)` moves `offset` back to the bookmark extracted by the marking function. Nothing is cleared really, `b`'s bytes stay where they are until the next allocation overwrites them, so any pointer still holding `b` is now dangling and has to be set to `nullptr`. `peak` doesn't move, because it records the most memory the arena has ever needed. 
```c
void qwen_arena_reset_to(QWEN_ARENA* arena, size_t mark);
```

**5. Releasing the memory back to the OS:** `qwen_arena_destroy(&arena)` returns the whole block to the OS with one `munmap()`, then zeroes the struct and sets `base` to `nullptr`. Calling it a second time returns an error instead of unmapping the block twice.
```c
QWEN_STATUS qwen_arena_destroy(QWEN_ARENA* arena);
```

### A note on memory alignment
The CPU does not transfer memory one byte at a time to its cache; depending on the architecture, the CPU can request a 64 or 128 byte block of memory in one go. This is called a [cache line](https://en.algorithmica.org/hpc/cpu-cache/cache-lines/). Accessing a single byte really means that the CPU will transfer the entire cache line containing the target byte.

A worse performance penalty happens when a single load straddles two 64 byte blocks, like a 32 byte SIMD load that starts 16 bytes before a cache line boundary. The CPU has to perform two cache line fetches, each containing a portion of the target data, and stitch them together. Modern CPUs do this in hardware, but it still costs extra, and it gets far worse when the split also crosses a page boundary.  

Memory alignment is crucial when storing data. It not only minimizes the number of cache lines an object touches (a 24 byte array that starts on a cache line boundary fits in a single line), it also prevents the memory straddling issue. In the arena, every allocation is aligned to the cache lines by padding the offset up to the next multiple of the cache line size. For instance, on Linux, a 24 byte array would be followed by 40 bytes of padding before the next allocation starts. 

```c
//      Apple M-series chips have differently sized cache lines than linux 
#ifdef __APPLE__
        static constexpr size_t MEMORY_ALIGNMENT =  128;
#elifdef __linux__
        static constexpr size_t MEMORY_ALIGNMENT =  64;
#else 
        #error "Unsupported Platform"
#endif
```


## 4. Comparison with [llama.cpp](https://github.com/ggml-org/llama.cpp)
**Similarities**

- **Up-front memory pools.** A `ggml_context` is itself a linear allocator over a fixed buffer: tensor headers are bumped into it, and the context is freed all at once.
- **The model file is `mmap`ed.** Both projects map the weight file by default (llama.cpp has a `--no-mmap` flag) instead of `read()`ing it.
- **Aligned tensor data.** ggml backend buffers also align every tensor, though only to 32 bytes, because that's all GGUF guarantees for mmap-ed data. `qwen.c` pads to a full cache line.
- **Sizing from the worst case.** ggml's graph allocator reserves the compute buffer by planning the worst-case graph up front (`ggml_gallocr_reserve`). `peak` plays a similar role here, though it's recorded after the fact rather than planned ahead.

**Differences**

| | `qwen` | llama.cpp |
|---|---|---|
| Weights | Copied out of the mapping and widened to f32 | Used **in place** from the mapped GGUF file on CPU (zero-copy), copied to VRAM when offloaded to a GPU; usually kept quantized and dequantized inside kernels |
| Pools | One arena for metadata, weights and run state | Separate buffers: a `no_alloc` metadata context, weight buffers, a KV cache buffer and a compute buffer |
| Activations | Fixed-size run-state buffers, allocated once in the same arena | `ggml_gallocr` analyses tensor lifetimes across the compute graph and reuses memory for intermediates |
| Devices | CPU only | Backend buffers (CPU, CUDA, Metal, Vulkan…), with layers split across devices |
| Failure cleanup | Mark/reset rollback | Free the context or buffer |

At this point, the most consequential difference is in the way that both memory allocators store model weights. I've chosen to widen the weights to 32 bit floats to keep my math kernels simple, but that comes at the cost of having to copy the weights from a mmap-ed safetensors file into my own memory arena. The more performant option would be to act on the read-only weights in the safetensors directly. That, though, is going to be explored at a later stage.

