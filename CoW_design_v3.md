
# CoW contract
## Smart pointers
- A smart pointer is not a type. It is the four fields of one array of one
  matrix: `A->x`, `A->x_mem`, `A->x_readonly`, and the new `A->x_refs`
  (same for p, h, b, i). I call this an *sptr*.
- `_readonly` is the old `_shallow` field, renamed and narrowed (below). The
  code still spells it `_shallow` until phase 5.
- Sptrs only exist inside a GrB_Matrix / GrB_Vector / GrB_Scalar. Workspace
  arrays stay plain `void *` + `uint64_t mem`.
- The per-matrix part (pointer, mem, flag, counter pointer) lives in the
  matrix struct, so in the **header arena**.
[!] The counter is the only shared part. It lives in the **data arena of the
  block it counts**, without exception. **Every block a matrix holds has
  one** (eager counters, decided with Dr. Davis on 2026-12-03): it is
  allocated when the matrix takes the block, not on the first share.
- The count is updated atomically.

## Sptr states
| state     | ptr  | readonly | refs           | freed by this matrix | may be written | may be counted |
|-----------|------|----------|----------------|----------------------|----------------|----------------|
| absent    | NULL | false    | NULL, or spare | n/a                  | n/a            | n/a            |
| read-only | set  | true     | NULL           | never                | never          | never          |
| counted   | set  | false    | non-NULL       | when count hits 0    | iff count == 1 | yes            |

- All-zero bytes is the absent state, so a cleared static header is valid.
  Absent is decided by `ptr == NULL`; drop leaves `_mem` as the free code
  always has (0, or an arena tag with size 0).
- A *spare* is the counter of a block handed to the user by an unload, kept
  in the now absent sptr, with the block's arena in `_mem` (size 0). The next
  adopt into that sptr reuses it if the new block is in the same arena, so an
  unload followed by a load (of the same block, typically) neither frees nor
  allocates. Best effort only: a drop, a share or a move into the sptr frees
  the spare.
- *read-only* means **this sptr does not own the block, and someone has
  promised the block outlives it**: never freed, never written. It is set in
  exactly five ways:
    1. the user loaded the array as `GxB_IS_READONLY`;
    2. a view of a read-only array inherits the flag;
    3. a read-only unload (below): the container vectors view the matrix's
       own blocks;
    4. `GB_Scalar_wrap`: the value sits in a stack buffer, in no arena;
    5. an internal view (`GB_cow_view`) of a block outside the viewer's
       data arena. Counting it would leave the temporary waiting on its
       arenas, and the next wait would copy the block at once. This is the old
       shallow behaviour, kept only for cross-arena temporaries.
- There is no uncounted "sole" state any more (the lazy design had one: an
  array held alone, with `refs == NULL`). A matrix that holds a block alone
  has count == 1. The cost is one 8-byte malloc per array taken; in return a
  share never allocates, never fails, and needs no compare-and-swap.

## CoW principles
- No block with count > 1 is ever modified. Reading any array is always
  legal.
- An in-place write to an existing array starts by *owning* it: nothing if
  count == 1; otherwise malloc the same size and a new counter, copy the
  **live bytes only**, drop the old reference. The new block has count 1.
- *Own for overwrite*: own without the memcpy, for a caller that will
  overwrite every live byte (count == 1 keeps the block). Plain own is
  always a correct substitute.
- Replacing an array just drops the old reference.
- To share, B's sptr gets A's pointer and mem word, and both point at the
  same counter, incremented. A share is always a whole block: there are no
  views into the middle of one (so no prefix shares). Sharing an array
  cannot fail: the counter already exists. Sharing a read-only source gives
  a read-only sptr: no count.
- The sharer takes the source's integer sizes (`p_is_32`, `j_is_32`,
  `i_is_32`). Converting them later is a write.
- Shares are made only within one data arena (`GB_cow_can_share`: the
  array exists, is not read-only, and is in the destination's data arena).
  Moving an array to another arena is a write (`GB_cow_set_arena` copies a
  shared one, and gives the block a new counter in the new arena either
  way). So a counted array is always in its holder's data arena, and
  `GB_shallow_arenas_ok` still checks only read-only arrays.
- A matrix returned to the user never holds a read-only sptr unless the user
  asked for one (a read-only load or unload). The two places a view can
  escape copy read-only arrays: `GB_transplant` and `GB_dup_worker`.
- Ownership is claimed by the non-kernel caller, before any kernel (factory,
  generic, JIT, PreJIT, CUDA) runs. Kernels never own, drop, or read `_refs`.
- A claim names only the arrays the method writes (`GB_COW_PTR_X`,
  `GB_COW_PTR_I` for zombies, ...). Never a blanket claim.

## Thread safety
- GraphBLAS rule, unchanged: many threads may read a matrix at once; a
  writer is alone on that matrix.
- Sharing from A is a *read* of A, so two threads can share from the same A
  at once. A share is one atomic increment of A's existing counter. The
  pointer `A->x_refs` changes only when A is written, so it is read plainly.
- Why `count == 1` can be trusted by a writer: a new reference can only be
  made from a matrix that already holds one. Since I am the only holder and
  no one is reading, the count will not change.
- Drop uses the result of the atomic decrement; it never re-reads the count.
- Increment: relaxed. Decrement: acquire-release.
- A share writes the *input's* counter: many readers of one matrix touch the
  same cache line, and an increment dirties the counter's page in a forked
  child too.
- The atomics do **not** depend on OpenMP (user threads exist without it):
  a 64-bit load and fetch-add. `_Interlocked*` for MSVC, `<stdatomic.h>`
  otherwise. They are in `GB_cow.c` for now and move to `GB_atomics.h`
  later. The MSVC branches are written but not compiled.

## Contract with the user application
- The user application **never** gets to own a reference.
- A raw pointer handed to the user (`GxB_Vector_unload`, export, unpack) is
  a plain block the user can free: count == 1 is handed over and the matrix
  keeps the counter as a spare; count > 1 is copied first (with a new
  counter, which becomes the spare), so it can now return
  `GrB_OUT_OF_MEMORY`.
- A raw pointer taken from the user (`GxB_Vector_load`) gets a counter with
  count 1: the spare if there is one in the block's arena, else a new one,
  so a load can now return `GrB_OUT_OF_MEMORY` (the block stays the
  user's). Unload then load of the same vector costs no malloc.
- `GxB_unload_Matrix_into_Container` just moves sptrs, counters included
  (`GB_cow_steal_to` into the x of each container vector). The copy, if
  any, is deferred to `GxB_Vector_unload`.
- Writing to a matrix with user read-only arrays still returns
  `GxB_OUTPUT_IS_READONLY`. `GB_is_shallow` becomes `GB_is_readonly`.
- Proposed API additions (phase 6):
    - `GrB_wait (A, GxB_MATERIALIZE_OWN)`: afterwards every array of A has
      count == 1, so a later unload is O(1). Before a fork this
      forces the copy in the parent.
    - Read-only unload, `GrB_Descriptor_set (desc, GxB_READONLY, GxB_UNLOAD)`
      passed to `GxB_unload_Matrix_into_Container`. See the next section.

## Read-only look (read-only unload, not implemented)
- The matrix is **not cleared** and its sptrs do not change state. The
  container vectors (and the container's Y) are read-only views of the
  matrix's own blocks: no count, no counter installed. `GxB_Vector_unload`
  of such a vector already returns the pointer with
  `handling = GxB_IS_READONLY` and no malloc.
- Lifetime: valid until the matrix is next modified or freed; use after that
  is undefined. The user never writes or frees them. "Modified" is any call
  that may write, move or free the matrix's arrays:
    - any call with the matrix as output, including `GrB_free`, a `GrB_wait`
      with work to do, a `GrB_set` of format, sparsity or integer sizes,
      clear, resize, a load into it, a default unload;
    - if the matrix is jumbled, also any call with it as an *input* (inputs
      are sorted in place). `GrB_wait (A, GrB_MATERIALIZE)` first rules this
      out.
  Reading the matrix, using it as an unjumbled input, `GrB_Matrix_dup` of it,
  and writes to *another* matrix that shares the block do not invalidate it.
- Cost: no malloc, no atomic, no counter. The unload still finishes pending
  work, so wait before a fork if the child must not write; the child can
  then take the look without dirtying a page. This is the fork-child path.
- A longer-lived look: dup the matrix (O(1)), take the look at the dup, and
  keep the dup as the anchor. No second API needed.
- Implementation: `GB_unload_into_container` passes `true` as each array's
  flag and skips the final `GB_phybix_free (A)`.

# CoW implementation
## GB_Matrix_content.h
- The raw pointers and `_mem` words are unchanged. Each array gains one
  flat field, a pointer to its counter (no nested struct; the debug checks
  stand in for the type safety one would give):
```c
int64_t *p_refs, *h_refs, *b_refs, *i_refs, *x_refs ;   // 40 bytes
// held: (*refs) >= 1.  read-only: NULL.  absent: NULL or a spare
```
- They sit at the **end** of the struct for now (header 240 -> 280 bytes),
  so every existing offset is unchanged and a stale JIT kernel still works.
  They move next to the `_mem` words with the **version bump** (the JIT cache
  is validated only by the version); PreJIT and CUDA are then rebuilt. No
  kernel source changes.
- The five `_shallow` flags are renamed `_readonly` (phase 5, mechanical, its
  own commit). `Y_shallow` is removed then: nothing sets it any more, and a
  matrix always owns its Y header.
- The counter is eager: allocated when a matrix takes a block (adopt) or
  makes one (own, set_arena), freed with the block, or kept as a spare when
  the block is handed to the user. The lazy design (allocate on the first
  share, install by CAS) was dropped on 2026-12-03: it made a share fallible
  and needed the CAS and an uncounted state.
- The counter is a plain `int64_t` with no stored mem word. Its mem word is
  inferred as `GB_mem (GB_arena (A->x_mem), sizeof (int64_t))`: it is
  allocated in the block's arena, a block never changes arena (a move to
  another arena gives it a new counter), and an 8-byte request is recorded
  as exactly 8. A spare keeps that arena in `_mem`, with size 0.
- Every holder has its own copy of `ptr` and `_mem`; they cannot diverge,
  since a shared block is immutable and realloc requires count == 1.

## Array functions (Source/cow/GB_cow.{h,c})
- The **only** functions that touch a counter or set the flag. The
  sptr-level helpers (`GB_sptr_*`) are `static` in `GB_cow.c`; no other
  file names an sptr.
- Arrays are named by the bit masks `GB_COW_PTR_P, _H, _Y, _B, _I, _X`, passed
  as an `int`; `GB_COW_PTR_PHBIX` is the five arrays, `GB_COW_PTR_PHYBIX`
  adds Y.
- Only share, view, steal and drop accept `GB_COW_PTR_Y`. The others never
  touch `A->Y`: a caller that gives a matrix a new h frees or rebuilds its
  Y, as before.
- A function that puts something into an array of C first drops what C holds
  there. The source is retained before the destination is dropped, so
  C == A and "C already shares this block" are safe.
- No `Werk` argument: the only failure is `GrB_OUT_OF_MEMORY`, which is
  never logged, and nothing uses the Werk stack or integer controls.

| function | does | fails |
|----------|------|-------|
| `GB_cow_adopt` | raw workspace block becomes C's array, count 1; `*ptr` set to NULL. Reuses the counter C gives up if it is in the block's arena (a spare, or the counter of a block C held alone), else allocates one | OOM (counter), C and `*ptr` unchanged |
| `GB_cow_adopt_readonly` | read-only view of memory the library does not own (ways 1, 3, 4 above) | never |
| `GB_cow_unload` | inverse of adopt: hand the block out (copy if count > 1) and keep its counter as a spare; read-only is returned with `*readonly` true | OOM, C unchanged |
| `GB_cow_share` | C shares the named arrays of A, with the scalars that describe them (p: plen, nvec, nvec_nonempty, p_is_32, nvals if sparse; h: j_is_32; b: nvals if bitmap; i: i_is_32, jumbled, nzombies; x: type, iso). Absent in A becomes absent in C. A is an input: only its counts change | OOM (Y header only), C unchanged |
| `GB_cow_view` | as share, but a block outside C's data arena is viewed read-only (way 5); C->Y's arrays follow the same rule | as share |
| `GB_cow_steal` | move the named arrays from A to C | never |
| `GB_cow_share_to`, `_view_to`, `_steal_to` | one array under another name (A->i as T->h; each array to a container vector's x). Copies only the integer size, and only between integer arrays; the caller sets every other scalar. All three return `void` | never |
| `GB_cow_drop` | let go; frees block and counter if last holder; never frees read-only; frees a spare | never |
| `GB_cow_own` | make writable in place; copies live bytes into C's data arena, with a new counter; read-only gets a counted copy too | OOM, C unchanged |
| `GB_cow_own_for_overwrite` | own without the copy | OOM, C unchanged |
| `GB_cow_can_share` | the share test above (exists, not read-only, same arena) | |
| `GB_cow_set_arena` | move an array held alone; copy a shared one; new counter either way | OOM, A unchanged |
| `GB_cow_is_shared` | any named array has count > 1 (false for read-only); method choice and asserts only | |

- Live bytes, computed in one place: plen+1 entries for p, plen for h, nvals
  (vlen*vdim if bitmap/full, 1 for an iso x) for b, i, x. Never an
  under-count: overflow or `C->magic != GB_MAGIC` copies the whole block, and
  the result is clamped to the block size. All new blocks are allocated
  before C changes.
- `GB_COW_PTR_Y` (only in share, view, steal, drop, and only with
  `GB_COW_PTR_H`): share
  gives C its own Y header sharing Y's p, i, x; steal moves the Y pointer;
  drop frees Y. Share or steal of h without Y frees C->Y (and A->Y on a
  steal); C builds its own if it needs one. Own of h leaves Y alone.
- An array allocated for a matrix must get its counter: it goes through
  `GB_cow_adopt` (which can fail), not a direct store
  (`T->i = GB_MALLOC_MEMORY (...)`). The lazy design allowed direct stores,
  and `gg/CoW-v3` still has them; each must be converted before that branch
  takes the eager layer.
- Realloc (`GB_ix_realloc`, `GB_hyper_realloc`, `GB_convert_int`) requires
  the caller to own the array first.
- Own for overwrite sites: `GB_subassign_24` (C = A, dense),
  `GB_ewise` (dense C = A+B, C not an input), `GB_convert_hyper_to_sparse`
  (a 2-entry p), `GB_concat_full`.
- Pending tuples are never shared (`GB_dup_worker` copies them). Zombies live
  in i and are shared with it; making or killing one is a write to i.
- `GB_get_arena_alias` / `GB_put_arena_alias` (draft, no callers yet) copy
  a whole header with `memcpy`, `_refs` included, without counting: fix them
  before CUDA uses them.
- Guards from the period when old shallow views and counted shares coexisted
  (kept): share/steal leave C's array alone if the source is a read-only view
  of C's own block; share keeps C->Y if it is already A->Y; adopting a block C
  already holds does nothing.

## Aliasing
- *aliased* (`GB_any_aliased`): the same object, or one holds a read-only
  view of the other's block. The only correctness question (make a
  temporary, then transplant). Two objects that share a counted block are not
  aliased: the writer owns first.
- *shared* (`GB_any_shared`): any block in common. Method choice only:
  `GB_accum_mask` must not pick subassign for C<M>=C when C and M share (a
  12x slowdown in draft A).

## Internal shallow views, replaced (phase 3)
| site | now |
|------|-----|
| `GB_shallow_copy` (apply, transpose, select) | views all of A, and A->Y (own Y header) |
| `GB_shallow_op` | views the pattern and Y, and x for an identity |
| `GB_transpose` | views A->[bx] (cheap cases), A->x, A->i as T->h, A->h as T->i |
| `GB_emult_08_phase2` | views `Ch` from M, A or B (found by pointer; `Ch_mem` is unused); the `GB_ewise` hand-off is deleted |
| `GB_hyper_shallow` (dot2 only) | views A->[pix], builds its header with `GB_new` (no struct memcpy), returns `GrB_Info` |
| `GB_Vector_diag` | nothing: it already steals from its own temporary |
| `GB_Scalar_wrap`, user read-only load | stay read-only (`GB_cow_adopt_readonly`) |

`GB_transplant` now steals counted shares and copies only read-only arrays,
which is where the apply, transpose and diag savings come from.


## Newly fallible
- Set on an existing entry, removeElement, `GxB_Vector_unload`, export,
  unpack, `GxB_Vector_load` (unless a spare is reused), import, pack,
  `GrB_wait`, the internal views that build a Y header, and any in-place
  method that used to need no memory can return `GrB_OUT_OF_MEMORY`. Helpers that wrote in
  place and returned `void`/`bool` now return `GrB_Info`
  (`GB_hyper_shallow`). The user guide needs a list.

## Debug and accounting
- `GB_DEBUG` snapshot: hashes the unclaimed shared arrays before a method,
  checks after (catches a write without a claim). Wired only into
  `GB_subassigner` and `GB_bitmap_assign`; other writers rely on tests.
- `GB_matvec_check` (`GB_cow_ok`): read-only implies refs == NULL; a held
  array has a counter with count >= 1; an absent array may hold a spare.
- Burble, per array, only from own: `(cow copy x)` for a shared array, `(cow
  replace x)` from own for overwrite, `(readonly copy x)`. Sharing is silent.
  Not reported for a matrix 1-by-1 or smaller.
- Not done: the `GB_DEBUG` registry of counted blocks (catches a direct free
  or store over a counted array); the `GB_NO_COW` kill switch (share always
  deep copies, an A/B baseline from one tree).
- `GB_memoryUsage` proposal: a shared block counts in full as `mem_deep` for
  every holder (stable, no atomics; the sum over-counts), plus 8 bytes per
  counter; `mem_shallow` becomes the read-only bytes. Open question for
  Dr. Davis.

# Plan and status
Branches on `GomezGab/GraphBLAS`, from upstream `dev2`: `gg/CoW-pr` (this
layer alone, nothing calls it) and `gg/CoW-v3` (the layer wired in). The
eager counters and the `GB_cow` names are in `gg/CoW-pr` only; `gg/CoW-v3`
still has the lazy `GB_phybix` layer.

| phase | what | status |
|-------|------|--------|
| 1 | fields, counter, atomics, the phybix layer; every free, move, realloc, arena move and user hand-off counter-aware | done |
| 2 | ownership claims at every in-place writer; debug snapshot; aliased/shared split | done |
| 4 | new sharing: dup (and Y), the eight memcpy'd whole arrays (dot3 `M->[ph]`, saxpy3 `B->h`, emult_04 `M->h`, emult_02 `A->[phi]`, select_sparse `A->h`, select_bitmap `A->x`, bitmap `C=A` assign `A->[bx]`, sort `P` from `C->[ph]`), `GrB_Matrix_diag`; row/col scale and assign 05e share through `GB_dup_worker` | done |
| 3 | replace internal shallow views, one site per commit | done |
| 5 | rename `_shallow` -> `_readonly`, `GB_is_shallow` -> `GB_is_readonly`, remove `Y_shallow` and dead shallow helpers | not done |
| 6 | `GxB_MATERIALIZE_OWN`, read-only unload | not done |
| 7 | eager counters and `GB_cow` names in the layer (`gg/CoW-pr`) | done |
| 8 | the same in `gg/CoW-v3`: every allocation into a matrix through adopt | not done |

