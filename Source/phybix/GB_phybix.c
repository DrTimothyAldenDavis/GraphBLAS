//------------------------------------------------------------------------------
// GB_phybix: copy-on-write arrays A->[p,h,b,i,x] and the A->Y hyper_hash
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// See GB_phybix.h for the four states of an array of a matrix (absent,
// read-only, sole, and counted) and for the user-thread-safety rules.

#include "GB.h"
#include "phybix/GB_phybix.h"

//==============================================================================
// (1) atomic operations on a reference counter
//==============================================================================

//------------------------------------------------------------------------------
// GB_refs_load: atomic read of the pointer to a reference counter
//------------------------------------------------------------------------------

static inline int64_t *GB_refs_load
(
    int64_t **refs          // &(A->x_refs), for example
)
{ 
    #if GB_COMPILER_MSC
    return ((int64_t *) _InterlockedCompareExchangePointer (
        (void * volatile *) refs, NULL, NULL)) ;
    #else
    return ((int64_t *) atomic_load_explicit (
        (volatile _Atomic uintptr_t *) refs, memory_order_acquire)) ;
    #endif
}

//------------------------------------------------------------------------------
// GB_refs_install: atomic install of a reference counter, if none is present
//------------------------------------------------------------------------------

// Returns true if (*refs) was NULL and is now the given counter.  Returns
// false otherwise, which can be spurious: the compare/exchange is the weak
// form, so the caller must read (*refs) again and retry if it is still NULL.

static inline bool GB_refs_install
(
    int64_t **refs,         // &(A->x_refs), for example
    int64_t *counter        // counter to install
)
{ 
    int64_t *expected = NULL ;
    #if UINTPTR_MAX > UINT32_MAX
    return (GB_ATOMIC_COMPARE_EXCHANGE_64 (refs, expected, counter)) ;
    #else
    return (GB_ATOMIC_COMPARE_EXCHANGE_32 (refs, expected, counter)) ;
    #endif
}

//------------------------------------------------------------------------------
// GB_count_load: atomic read of a reference count
//------------------------------------------------------------------------------

static inline int64_t GB_count_load
(
    int64_t *count
)
{ 
    #if GB_COMPILER_MSC
    return (_InterlockedCompareExchange64 ((int64_t volatile *) count, 0, 0)) ;
    #else
    return (atomic_load_explicit ((volatile _Atomic int64_t *) count,
        memory_order_acquire)) ;
    #endif
}

//------------------------------------------------------------------------------
// GB_count_add: atomic count += delta; returns the new count
//------------------------------------------------------------------------------

// An increment needs no ordering: a new holder is always created from an
// existing one, so the count cannot reach zero underneath it.  A decrement
// must be ordered, so that the thread that frees the block sees all writes
// made by the other holders.

static inline int64_t GB_count_add
(
    int64_t *count,
    int64_t delta           // +1 or -1
)
{
    #if GB_COMPILER_MSC
    // _InterlockedExchangeAdd64 is not available on all targets, so use the
    // compare/exchange, which GB_atomics.h already requires.
    int64_t old = (*((int64_t volatile *) count)) ;
    while (true)
    {
        int64_t seen = _InterlockedCompareExchange64 (
            (int64_t volatile *) count, old + delta, old) ;
        if (seen == old)
        { 
            return (old + delta) ;
        }
        old = seen ;
    }
    #else
    return (delta + atomic_fetch_add_explicit (
        (volatile _Atomic int64_t *) count, delta,
        (delta > 0) ? memory_order_relaxed : memory_order_acq_rel)) ;
    #endif
}

//==============================================================================
// (2) GB_sptr: a single array of a single matrix
//==============================================================================

typedef struct
{
    void **p ;          // &(A->x): the block
    uint64_t *mem ;     // &(A->x_mem): its size and arena
    bool *readonly ;    // &(A->x_shallow): true if read-only
    int64_t **refs ;    // &(A->x_refs): its reference counter, or NULL
}
GB_sptr ;

#define GB_SPTR(A,a)                                                    \
    ((GB_sptr) { (void **) &((A)->a), &((A)->a ## _mem),                \
        &((A)->a ## _shallow), &((A)->a ## _refs) })

// the 5 arrays of a matrix, in the order they are handled
#define GB_NARRAYS 5
static const GB_arrays GB_ARRAYS [GB_NARRAYS] =
    { 
        GB_ARRAY_P,
        GB_ARRAY_H,
        GB_ARRAY_B,
        GB_ARRAY_I,
        GB_ARRAY_X
    } ;

// their names, for the burble
static const char *GB_ARRAY_NAMES [GB_NARRAYS] = { "p", "h", "b", "i", "x" } ;

#define GB_INTEGER_ARRAYS (GB_ARRAY_P | GB_ARRAY_H | GB_ARRAY_I)

#define GB_IS_ONE_ARRAY(which)                 \
    ((which) == GB_ARRAY_P ||                  \
     (which) == GB_ARRAY_H ||                  \
     (which) == GB_ARRAY_B ||                  \
     (which) == GB_ARRAY_I ||                  \
     (which) == GB_ARRAY_X)

//------------------------------------------------------------------------------
// GB_sptr_get: get the sptr of one array of a matrix
//------------------------------------------------------------------------------

static inline GB_sptr GB_sptr_get
(
    GrB_Matrix A,
    GB_arrays which         // a single array, not GB_ARRAY_Y
)
{
    ASSERT (A != NULL) ;
    switch (which)
    {
        case GB_ARRAY_P : return (GB_SPTR (A, p)) ;
        case GB_ARRAY_H : return (GB_SPTR (A, h)) ;
        case GB_ARRAY_B : return (GB_SPTR (A, b)) ;
        case GB_ARRAY_I : return (GB_SPTR (A, i)) ;
        case GB_ARRAY_X : return (GB_SPTR (A, x)) ;
        default         : ASSERT (false) ;
    }
    return ((GB_sptr) { NULL, NULL, NULL, NULL }) ;
}

//------------------------------------------------------------------------------
// GB_sptr_index: the position of an array in GB_ARRAYS and GB_ARRAY_NAMES
//------------------------------------------------------------------------------

static inline int GB_sptr_index
(
    GB_arrays which         // a single array, not GB_ARRAY_Y
)
{
    switch (which)
    {
        case GB_ARRAY_P : return (0) ;
        case GB_ARRAY_H : return (1) ;
        case GB_ARRAY_B : return (2) ;
        case GB_ARRAY_I : return (3) ;
        case GB_ARRAY_X : return (4) ;
        default         : ASSERT (false) ;
    }
    return (0) ;
}

//------------------------------------------------------------------------------
// GB_SPTR_REFS_MEM: the mem state of the reference counter of an sptr
//------------------------------------------------------------------------------

#define GB_SPTR_REFS_MEM(s) (GB_mem (GB_arena (*((s).mem)), sizeof (int64_t)))

//------------------------------------------------------------------------------
// GB_sptr_set: set all four components of an sptr
//------------------------------------------------------------------------------

static inline void GB_sptr_set
(
    GB_sptr s,
    void *p,
    uint64_t mem,
    bool readonly,
    int64_t *refs
)
{ 
    (*(s.p)) = p ;
    (*(s.mem)) = mem ;
    (*(s.readonly)) = readonly ;
    (*(s.refs)) = refs ;
}

//------------------------------------------------------------------------------
// GB_is_sptr_exclusive: true if the matrix alone holds the block of an sptr
//------------------------------------------------------------------------------

static inline bool GB_is_sptr_exclusive
(
    GB_sptr s
)
{
    if ((*(s.p)) == NULL || (*(s.readonly)))
    { 
        // absent or read-only
        return (false) ;
    }
    int64_t *refs = (*(s.refs)) ;
    return (refs == NULL || GB_count_load (refs) == 1) ;
}

//------------------------------------------------------------------------------
// GB_sptr_retain: add a holder to the block of an sptr
//------------------------------------------------------------------------------

// This can be called by multiple threads at the same time since it is a "read"
// operation.

static GrB_Info GB_sptr_retain
(
    GB_sptr src,
    int64_t **refs_handle
)
{

    (*refs_handle) = NULL ;
    if ((*(src.p)) == NULL || (*(src.readonly)))
    { 
        // absent or read-only: nothing to count
        return (GrB_SUCCESS) ;
    }

    int64_t *refs = GB_refs_load (src.refs) ;
    if (refs == NULL)
    {
        // The block has a single holder, with no counter.  Create one in the
        // arena of the block, with a count of 2: the source and the new
        // holder.
        uint64_t mine_mem = GB_mem (GB_arena (*(src.mem)), 0) ;
        int64_t *mine = GB_MALLOC_MEMORY (1, sizeof (int64_t), &mine_mem) ;
        if (mine == NULL)
        { 
            // out of memory
            return (GrB_OUT_OF_MEMORY) ;
        }
        ASSERT (mine_mem == GB_SPTR_REFS_MEM (src)) ;
        (*mine) = 2 ;
        while (refs == NULL)
        {
            if (GB_refs_install (src.refs, mine))
            { 
                // this thread installed its counter
                (*refs_handle) = mine ;
                return (GrB_SUCCESS) ;
            }
            // Either another thread installed its counter first, or the weak
            // compare/exchange failed spuriously (it can on ARM and POWER, even
            // if src.refs is NULL).  Neither is an error: look again.
            refs = GB_refs_load (src.refs) ;
        }
        // another thread won; use its counter instead
        GB_FREE_MEMORY (&mine, mine_mem) ;
    }

    GB_count_add (refs, 1) ;
    (*refs_handle) = refs ;
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_sptr_release: undo GB_sptr_retain (for error clean up)
//------------------------------------------------------------------------------

// The source still holds the block, so the count cannot reach zero.  The
// counter stays with the source even if this drops the count back to 1.

static inline void GB_sptr_release
(
    int64_t *refs           // the counter returned by GB_sptr_retain
)
{
    if (refs != NULL)
    { 
        #ifdef GB_DEBUG
        int64_t count =
        #endif
        GB_count_add (refs, -1) ;
        ASSERT (count >= 1) ;
    }
}

//------------------------------------------------------------------------------
// GB_sptr_drop: let go of the block of an sptr; the sptr becomes absent
//------------------------------------------------------------------------------

// The block is freed, with its reference counter, if this sptr was its last
// holder.  A read-only block is not freed.  The sptr is left as GB_phy_free
// and GB_bix_free leave an array they have freed.

static void GB_sptr_drop
(
    GB_sptr s
)
{
    if ((*(s.p)) != NULL && !(*(s.readonly)))
    {
        bool last = true ;
        // a plain read: the matrix of s is being written, so no other thread
        // can install a counter in it
        int64_t *refs = (*(s.refs)) ;
        if (refs != NULL)
        {
            // decide with the result of the decrement; the count must not be
            // read again, since the counter can be freed by another holder
            last = (GB_count_add (refs, -1) == 0) ;
            if (last)
            { 
                GB_FREE_MEMORY (&refs, GB_SPTR_REFS_MEM (s)) ;
            }
        }
        if (last)
        { 
            GB_FREE_MEMORY (s.p, *(s.mem)) ;
        }
    }
    GB_sptr_set (s, NULL, 0, false, NULL) ;
}

//------------------------------------------------------------------------------
// GB_sptr_move: move an sptr
//------------------------------------------------------------------------------

// The destination must be absent.  The reference counter moves with the block
// and the count does not change.

static inline void GB_sptr_move
(
    GB_sptr dest,
    GB_sptr src
)
{ 
    ASSERT ((*(dest.p)) == NULL && (*(dest.refs)) == NULL) ;
    GB_sptr_set (dest, *(src.p), *(src.mem), *(src.readonly), *(src.refs)) ;
    GB_sptr_set (src, NULL, 0, false, NULL) ;
}

//------------------------------------------------------------------------------
// GB_sptr_views: true if an sptr is a read-only view of dest's block
//------------------------------------------------------------------------------

static inline bool GB_sptr_views
(
    const GB_sptr src,
    const GB_sptr dest
)
{ 
    return ((*(src.readonly)) && (*(src.p)) != NULL &&
        (*(src.p)) == (*(dest.p)) && !(*(dest.readonly))) ;
}

//------------------------------------------------------------------------------
// GB_sptr_in_other_arena: true if an sptr holds a block outside an arena
//------------------------------------------------------------------------------

// GB_phybix_view and GB_phbix_view_to view such a block read-only instead of
// counting it.

static inline bool GB_sptr_in_other_arena
(
    const GB_sptr s,
    int arena
)
{ 
    return ((*(s.p)) != NULL && !(*(s.readonly)) &&
        GB_arena (*(s.mem)) != arena) ;
}

//==============================================================================
// (3) GB_phybix: the arrays of a matrix
//==============================================================================

//------------------------------------------------------------------------------
// GB_phbix_copy_is_32: copy the integer size of an array to another name
//------------------------------------------------------------------------------

// Only the integer arrays (A->p, A->h, and A->i) have an integer size.  If
// either array is A->b or A->x, nothing is done.

static inline void GB_phbix_copy_is_32
(
    const GrB_Matrix C,
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    bool A_is_32,           // integer size of the array of A
    GB_arrays a_which       // a single array, not GB_ARRAY_Y
)
{
    if ((c_which & GB_INTEGER_ARRAYS) && (a_which & GB_INTEGER_ARRAYS))
    {
        switch (c_which)
        {
            case GB_ARRAY_P : C->p_is_32 = A_is_32 ; break ;
            case GB_ARRAY_H : C->j_is_32 = A_is_32 ; break ;
            case GB_ARRAY_I : C->i_is_32 = A_is_32 ; break ;
            default         : ASSERT (false) ; break ;
        }
    }
}

static inline bool GB_phbix_is_32
(
    const GrB_Matrix A,
    GB_arrays which         // a single array, not GB_ARRAY_Y
)
{ 
    return ((which == GB_ARRAY_P) ? A->p_is_32 :
           ((which == GB_ARRAY_H) ? A->j_is_32 :
           ((which == GB_ARRAY_I) ? A->i_is_32 : false))) ;
}

//------------------------------------------------------------------------------
// GB_phbix_live_bytes: # of bytes of an array of a matrix that are in use
//------------------------------------------------------------------------------

// A block can be larger than the part of it that the matrix uses (from
// GB_ix_realloc, or an array loaded by the user with a larger size).  Only the
// live part is copied when an array is copied.  The result is never less than
// what the matrix uses: if the counts of A cannot be trusted, or they do not
// fit the block, the whole block is live.

static uint64_t GB_phbix_live_bytes
(
    const GrB_Matrix A,
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    uint64_t memsize        // size of the block
)
{
    if (A->magic != GB_MAGIC)
    { 
        // A is still being built, so its counts may not be valid yet
        return (memsize) ;
    }
    // # of entries held: zombies count, as do all positions of a bitmap.  Not
    // GB_nnz_held, which returns 0 if A->x is NULL.  If A->p is absent, A is
    // treated as bitmap or full; that is an upper bound if A is in fact a
    // sparse matrix whose A->p has been dropped or unloaded.
    int64_t nheld = (A->p != NULL) ? A->nvals : GB_nnz_full (A) ;
    int64_t n ;             // # of entries of the array in use
    uint64_t size ;         // size of each entry
    switch (which)
    {
        case GB_ARRAY_P : 
            n = A->plen + 1 ;
            size = A->p_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
            break ;
        case GB_ARRAY_H : 
            n = A->plen ;
            size = A->j_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
            break ;
        case GB_ARRAY_B : 
            n = nheld ;
            size = sizeof (int8_t) ;
            break ;
        case GB_ARRAY_I : 
            n = nheld ;
            size = A->i_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
            break ;
        case GB_ARRAY_X : 
            n = A->iso ? 1 : nheld ;
            size = A->type->size ;
            break ;
        default : 
            ASSERT (false) ;
            return (memsize) ;
    }
    uint64_t live ;
    if (n < 0 || !GB_uint64_multiply (&live, (uint64_t) n, size))
    { 
        // the counts are out of range: keep the whole block
        return (memsize) ;
    }
    return (GB_IMIN (live, memsize)) ;
}

//------------------------------------------------------------------------------
// GB_phbix_copy_scalars: copy the components that describe an array
//------------------------------------------------------------------------------

// This must be done before the array itself is moved out of A.

static void GB_phbix_copy_scalars
(
    GrB_Matrix C,
    const GrB_Matrix A,
    GB_arrays which         // a single array, not GB_ARRAY_Y
)
{
    switch (which)
    {
        case GB_ARRAY_P : 
            C->plen = A->plen ;
            C->nvec = A->nvec ;
            GB_nvec_nonempty_set (C, GB_nvec_nonempty_get (A)) ;
            C->p_is_32 = A->p_is_32 ;
            if (A->p != NULL)
            { 
                // A is sparse or hypersparse
                C->nvals = A->nvals ;
            }
            break ;
        case GB_ARRAY_H : 
            C->j_is_32 = A->j_is_32 ;
            break ;
        case GB_ARRAY_B : 
            if (A->b != NULL)
            { 
                // A is bitmap
                C->nvals = A->nvals ;
            }
            break ;
        case GB_ARRAY_I : 
            C->i_is_32 = A->i_is_32 ;
            C->jumbled = A->jumbled ;
            C->nzombies = A->nzombies ;
            break ;
        case GB_ARRAY_X : 
            C->type = A->type ;
            C->iso = A->iso ;
            break ;
        default : 
            ASSERT (false) ;
            break ;
    }
}

//------------------------------------------------------------------------------
// GB_phybix_drop_Y: free the C->Y hyper_hash
//------------------------------------------------------------------------------

// The arrays of C->Y can be shared with the hyper_hash of another matrix, so
// they are dropped, not freed.  C->Y_shallow is still honored: it is used by
// the existing shallow methods until they are replaced.

static void GB_phybix_drop_Y
(
    GrB_Matrix C
)
{
    if (C->Y != NULL && !C->Y_shallow)
    { 
        GB_phybix_drop (C->Y, GB_PHYBIX) ;
        GB_Matrix_free (&(C->Y)) ;
    }
    C->Y = NULL ;
    C->Y_shallow = false ;
}

//------------------------------------------------------------------------------
// GB_phybix_share_Y: create a hyper_hash that shares the arrays of another
//------------------------------------------------------------------------------

static GrB_Info GB_phybix_share_worker
(
    GrB_Matrix C,
    const GrB_Matrix A,
    GB_arrays which,
    bool view
) ;

#undef  GB_FREE_ALL
#define GB_FREE_ALL GB_Matrix_free (Yhandle) ;

static GrB_Info GB_phybix_share_Y
(
    GrB_Matrix *Yhandle,    // new hyper_hash, with its own header
    const GrB_Matrix AY,    // hyper_hash to share
    const int data_arena,   // data arena of the matrix that gets (*Yhandle)
    bool view               // true for GB_phybix_view
)
{
    ASSERT (Yhandle != NULL && (*Yhandle) == NULL) ;
    ASSERT (AY != NULL && AY->Y == NULL) ;
    ASSERT (!GB_PENDING (AY)) ;

    // the header of a hyper_hash is in the data arena of its matrix
    GrB_Info info ;
    GB_OK (GB_new (Yhandle, // new header
        AY->type, AY->vlen, AY->vdim, GB_ph_null, AY->is_csc,
        GB_sparsity (AY), AY->hyper_switch, AY->plen,
        AY->p_is_32, AY->j_is_32, AY->i_is_32, data_arena, data_arena)) ;

    GrB_Matrix Y = (*Yhandle) ;
    // AY has no hyper_hash of its own, so GB_ARRAY_Y does nothing here.  If
    // this fails, Y is unchanged, and thus has no content.
    GB_OK (GB_phybix_share_worker (Y, AY, GB_PHYBIX, view)) ;

    Y->sparsity_control = AY->sparsity_control ;
    Y->no_hyper_hash = AY->no_hyper_hash ;
    Y->magic = AY->magic ;
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_phbix_own_worker: make arrays of a matrix writable in place
//------------------------------------------------------------------------------

#undef  GB_FREE_ALL
#define GB_FREE_ALL                                                     \
{                                                                       \
    for (int t = 0 ; t < GB_NARRAYS ; t++)                              \
    {                                                                   \
        GB_FREE_MEMORY (&(block [t]), block_mem [t]) ;                  \
    }                                                                   \
}

static GrB_Info GB_phbix_own_worker
(
    GrB_Matrix C,
    GB_arrays which,        // any arrays, but not GB_ARRAY_Y
    bool keep,              // if true, keep the contents of each array
    int nthreads
)
{

    ASSERT (C != NULL) ;
    ASSERT ((which & GB_ARRAY_Y) == 0) ;

    //--------------------------------------------------------------------------
    // allocate a new block for each array that C does not hold alone
    //--------------------------------------------------------------------------

    // All blocks are allocated before C is changed, so that C is unchanged if
    // out of memory.

    void *block [GB_NARRAYS] ;
    uint64_t block_mem [GB_NARRAYS] ;
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        block [k] = NULL ;
        block_mem [k] = GB_mem (C->data_arena, 0) ;
    }

    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if ((which & GB_ARRAYS [k]) == 0)
        { 
            // this array is not named
            continue ;
        }
        GB_sptr s = GB_sptr_get (C, GB_ARRAYS [k]) ;
        if ((*(s.p)) == NULL || GB_is_sptr_exclusive (s))
        { 
            // absent or already held by C alone
            continue ;
        }
        // shared with another matrix, or read-only
        block [k] = GB_MALLOC_MEMORY (GB_memsize (*(s.mem)), sizeof (GB_void),
            &(block_mem [k])) ;
        if (block [k] == NULL)
        {
            // out of memory: C is unchanged
            GB_FREE_ALL ;
            return (GrB_OUT_OF_MEMORY) ;
        }
    }

    //--------------------------------------------------------------------------
    // replace each such array of C
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if (block [k] != NULL)
        {
            GB_sptr s = GB_sptr_get (C, GB_ARRAYS [k]) ;
            // This is the work that sharing an array puts off, so report it:
            // "(cow copy x)" if C->x was shared with another matrix,
            // "(cow replace x)" if it is replaced without a copy, and
            // "(readonly copy x)" if C->x was read-only.
            GB_BURBLE_MATRIX (C, "(%s %s %s) ",
                (*(s.readonly)) ? "readonly" : "cow",
                keep ? "copy" : "replace", GB_ARRAY_NAMES [k]) ;
            if (keep)
            { 
                uint64_t live = GB_phbix_live_bytes (C, GB_ARRAYS [k],
                    GB_memsize (*(s.mem))) ;
                GB_memcpy (block [k], GB_arena (block_mem [k]), *(s.p),
                    GB_arena (*(s.mem)), live, nthreads) ;
            }
            // let go of the old block only after it has been copied
            GB_sptr_drop (s) ;
            GB_sptr_set (s, block [k], block_mem [k], false, NULL) ;
        }
    }

    // C->Y is left alone: a copy of C->h has the same content, so C->Y is
    // still valid.  A caller that then changes C->h must free C->Y, as it
    // must today.
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_phbix_adopt: a matrix takes a raw block as one of its arrays
//------------------------------------------------------------------------------

void GB_phbix_adopt
(
    // input/output:
    GrB_Matrix C,           // matrix that adopts the block
    // input:
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    // input/output:
    void **ptr,             // the block; set to NULL on output
    // input:
    uint64_t ptr_mem        // size and arena of the block
)
{

    GB_sptr c = GB_sptr_get (C, which) ;
    void *block = (ptr == NULL) ? NULL : (*ptr) ;
    if (block != NULL && block == (*(c.p)))
    {
        // C already holds this block, and must hold it alone
        ASSERT (GB_is_sptr_exclusive (c)) ;
        if (ptr != c.p)
        { 
            (*ptr) = NULL ;
        }
        return ;
    }

    GB_sptr_drop (c) ;
    if (block == NULL)
    { 
        // C's array is absent, as GB_new leaves it
        GB_sptr_set (c, NULL, GB_mem (GB_arena (ptr_mem), 0), false, NULL) ;
    }
    else
    { 
        // C holds the block alone
        GB_sptr_set (c, block, ptr_mem, false, NULL) ;
        (*ptr) = NULL ;
    }
}

//------------------------------------------------------------------------------
// GB_phbix_adopt_readonly: a matrix views a block that GraphBLAS does not own
//------------------------------------------------------------------------------

void GB_phbix_adopt_readonly
(
    // input/output:
    GrB_Matrix C,           // matrix that views the block
    // input:
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    void *ptr,              // the block
    uint64_t ptr_mem        // size and arena of the block
)
{

    GB_sptr c = GB_sptr_get (C, which) ;
    if (ptr != NULL && ptr == (*(c.p)))
    { 
        // C already holds this block; it cannot be both held and viewed
        ASSERT (*(c.readonly)) ;
        return ;
    }

    GB_sptr_drop (c) ;
    if (ptr != NULL)
    { 
        GB_sptr_set (c, ptr, ptr_mem, true, NULL) ;
    }
}

//------------------------------------------------------------------------------
// GB_phbix_unload: a matrix hands one of its arrays to the caller
//------------------------------------------------------------------------------

#undef  GB_FREE_ALL
#define GB_FREE_ALL ;

GrB_Info GB_phbix_unload
(
    // input/output:
    GrB_Matrix C,           // matrix to unload the array from
    // input:
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    // output:
    void **ptr,             // the block
    uint64_t *ptr_mem,      // size and arena of the block
    bool *readonly          // true if the block is read-only
)
{

    ASSERT (ptr != NULL && ptr_mem != NULL && readonly != NULL) ;
    GB_sptr c = GB_sptr_get (C, which) ;
    (*ptr) = NULL ;
    (*ptr_mem) = (*(c.mem)) ;
    (*readonly) = false ;

    if ((*(c.p)) != NULL)
    {
        if (*(c.readonly))
        { 
            // the block is not C's to give away; the caller must not free it
            (*readonly) = true ;
        }
        else
        {
            // the caller gets a plain block that it can free, so C must be its
            // only holder.  A block shared with another matrix is copied.  If
            // out of memory, C is unchanged.
            GrB_Info info ;
            GB_OK (GB_phbix_own_worker (C, which, true,
                GB_Context_nthreads_max ( ))) ;
            // a block that was once shared still has its counter
            int64_t *refs = (*(c.refs)) ;
            if (refs != NULL)
            { 
                ASSERT (GB_count_load (refs) == 1) ;
                GB_FREE_MEMORY (&refs, GB_SPTR_REFS_MEM (c)) ;
            }
        }
        (*ptr) = (*(c.p)) ;
        (*ptr_mem) = (*(c.mem)) ;
    }

    // the array is now absent in C, and nothing is freed
    GB_sptr_set (c, NULL, 0, false, NULL) ;
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_phybix_share_worker: a matrix shares or views arrays of another matrix
//------------------------------------------------------------------------------

#undef  GB_FREE_ALL
#define GB_FREE_ALL                                                     \
{                                                                       \
    for (int t = 0 ; t < GB_NARRAYS ; t++)                              \
    {                                                                   \
        GB_sptr_release (refs [t]) ;                                    \
    }                                                                   \
    if (Y != NULL)                                                      \
    {                                                                   \
        GB_phybix_drop (Y, GB_PHYBIX) ;                                 \
        GB_Matrix_free (&Y) ;                                           \
    }                                                                   \
}

static GrB_Info GB_phybix_share_worker
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    GB_arrays which,        // any combination of GB_ARRAY_*
    bool view               // if true, view the blocks not in C's data arena
)
{

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    ASSERT (C != NULL && A != NULL) ;
    // the hyper_hash is only valid with the hyperlist it was built from
    ASSERT ((which & GB_ARRAY_Y) == 0 || (which & GB_ARRAY_H) != 0) ;
    if (C == A)
    { 
        // C already holds all of its own arrays
        return (GrB_SUCCESS) ;
    }

    //--------------------------------------------------------------------------
    // do everything that can fail, before C is changed
    //--------------------------------------------------------------------------

    // If C->Y and A->Y are already the same hyper_hash (one is a shallow copy
    // of the other, made by the existing shallow methods), it is valid for
    // A->h, which C is about to hold.  It is kept as-is: freeing it could
    // leave the other matrix with a dangling A->Y.
    bool same_Y = (C->Y != NULL && C->Y == A->Y) ;

    GrB_Info info ;
    GrB_Matrix Y = NULL ;
    int64_t *refs [GB_NARRAYS] ;
    bool view_only [GB_NARRAYS] ;
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    { 
        refs [k] = NULL ;
        view_only [k] = false ;
    }

    if ((which & GB_ARRAY_Y) && A->Y != NULL && !same_Y)
    { 
        GB_OK (GB_phybix_share_Y (&Y, A->Y, C->data_arena, view)) ;
    }

    // C is added as a holder of each block before it drops any of its own
    // arrays, in case C already shares some of them with A.  If out of memory,
    // C is unchanged.
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if (which & GB_ARRAYS [k])
        {
            GB_sptr a = GB_sptr_get (A, GB_ARRAYS [k]) ;
            view_only [k] = view && GB_sptr_in_other_arena (a, C->data_arena) ;
            if (view_only [k])
            { 
                // a read-only view of a block in another arena: not counted
                continue ;
            }
            GB_OK (GB_sptr_retain (a, &(refs [k]))) ;
        }
    }

    //--------------------------------------------------------------------------
    // C lets go of its own arrays and takes those of A
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if (which & GB_ARRAYS [k])
        {
            GB_sptr c = GB_sptr_get (C, GB_ARRAYS [k]) ;
            GB_sptr a = GB_sptr_get (A, GB_ARRAYS [k]) ;
            if (!GB_sptr_views (a, c))
            {
                GB_sptr_drop (c) ;
                if ((*(a.p)) != NULL)
                { 
                    // sole or counted in A: counted in C, with the same
                    // counter.  read-only in A, or a view of a block in
                    // another arena: read-only in C, no counter.
                    GB_sptr_set (c, *(a.p), *(a.mem),
                        *(a.readonly) || view_only [k], refs [k]) ;
                }
            }
            GB_phbix_copy_scalars (C, A, GB_ARRAYS [k]) ;
        }
    }

    //--------------------------------------------------------------------------
    // C->h has changed, so its prior C->Y is no longer valid
    //--------------------------------------------------------------------------

    if ((which & GB_ARRAY_H) && !same_Y)
    { 
        GB_phybix_drop_Y (C) ;
        C->Y = Y ;
    }
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_phybix_share: a matrix shares arrays of another matrix
//------------------------------------------------------------------------------

GrB_Info GB_phybix_share
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    GB_arrays which         // any combination of GB_ARRAY_*
)
{ 
    return (GB_phybix_share_worker (C, A, which, false)) ;
}

//------------------------------------------------------------------------------
// GB_phybix_view: share the arrays in C's data arena, view the others
//------------------------------------------------------------------------------

GrB_Info GB_phybix_view
(
    // input/output:
    GrB_Matrix C,           // matrix that views the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    GB_arrays which         // any combination of GB_ARRAY_*
)
{ 
    return (GB_phybix_share_worker (C, A, which, true)) ;
}

//------------------------------------------------------------------------------
// GB_phybix_steal: a matrix takes arrays from another matrix
//------------------------------------------------------------------------------

void GB_phybix_steal
(
    // input/output:
    GrB_Matrix C,           // matrix that receives the arrays
    GrB_Matrix A,           // matrix that gives them up
    // input:
    GB_arrays which         // any combination of GB_ARRAY_*
)
{

    ASSERT (C != NULL && A != NULL) ;
    ASSERT ((which & GB_ARRAY_Y) == 0 || (which & GB_ARRAY_H) != 0) ;
    if (C == A)
    { 
        return ;
    }

    //--------------------------------------------------------------------------
    // move the arrays
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if (which & GB_ARRAYS [k])
        {
            GB_sptr c = GB_sptr_get (C, GB_ARRAYS [k]) ;
            GB_sptr a = GB_sptr_get (A, GB_ARRAYS [k]) ;
            GB_phbix_copy_scalars (C, A, GB_ARRAYS [k]) ;
            if (GB_sptr_views (a, c))
            { 
                // C keeps its own block; A just lets go of its view
                GB_sptr_drop (a) ;
                continue ;
            }
            // if C and A share the block, this just lowers its count
            GB_sptr_drop (c) ;
            GB_sptr_move (c, a) ;
        }
    }

    //--------------------------------------------------------------------------
    // move the hyper_hash
    //--------------------------------------------------------------------------

    if (which & GB_ARRAY_H)
    {
        // neither C->h nor A->h are what they were, so the hyper_hash of each
        // is no longer valid, unless A->Y moves to C along with A->h
        GrB_Matrix Y = NULL ;
        bool Y_shallow = false ;
        if (which & GB_ARRAY_Y)
        {
            if (C->Y == A->Y)
            { 
                // one of them is a shallow copy of the other; C keeps it, and
                // owns it if either one did
                Y = C->Y ;
                Y_shallow = C->Y_shallow && A->Y_shallow ;
                C->Y = NULL ;
            }
            else
            { 
                Y = A->Y ;
                Y_shallow = A->Y_shallow ;
            }
            A->Y = NULL ;
            A->Y_shallow = false ;
        }
        GB_phybix_drop_Y (C) ;
        GB_phybix_drop_Y (A) ;
        C->Y = Y ;
        C->Y_shallow = Y_shallow ;
    }
}

//------------------------------------------------------------------------------
// GB_phbix_can_share: true if an array can be shared instead of copied
//------------------------------------------------------------------------------

bool GB_phbix_can_share
(
    // input:
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which,      // a single array, not GB_ARRAY_Y
    int data_arena          // data arena of the matrix that would share it
)
{ 
    ASSERT (A != NULL) ;
    GB_sptr a = GB_sptr_get (A, a_which) ;
    return ((*(a.p)) != NULL && !(*(a.readonly)) &&
        GB_arena (*(a.mem)) == data_arena) ;
}

//------------------------------------------------------------------------------
// GB_phbix_share_to_worker: share or view an array under a different name
//------------------------------------------------------------------------------

#undef  GB_FREE_ALL
#define GB_FREE_ALL ;

static GrB_Info GB_phbix_share_to_worker
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the array
    // input:
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which,      // a single array, not GB_ARRAY_Y
    bool view               // if true, view a block not in C's data arena
)
{

    ASSERT (GB_IS_ONE_ARRAY (c_which)) ;
    ASSERT (GB_IS_ONE_ARRAY (a_which)) ;
    GB_sptr c = GB_sptr_get (C, c_which) ;
    GB_sptr a = GB_sptr_get (A, a_which) ;
    if (c.p == a.p)
    { 
        // the same array of the same matrix
        return (GrB_SUCCESS) ;
    }

    // C is added as a holder before it drops its own array.  If out of
    // memory, C is unchanged.
    GrB_Info info ;
    int64_t *refs = NULL ;
    bool view_only = view && GB_sptr_in_other_arena (a, C->data_arena) ;
    if (!view_only)
    { 
        GB_OK (GB_sptr_retain (a, &refs)) ;
    }

    bool is_32 = GB_phbix_is_32 (A, a_which) ;
    if (!GB_sptr_views (a, c))
    {
        GB_sptr_drop (c) ;
        if ((*(a.p)) != NULL)
        { 
            GB_sptr_set (c, *(a.p), *(a.mem), *(a.readonly) || view_only,
                refs) ;
        }
    }

    GB_phbix_copy_is_32 (C, c_which, is_32, a_which) ;
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_phbix_share_to: share an array under a different name
//------------------------------------------------------------------------------

GrB_Info GB_phbix_share_to
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the array
    // input:
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which       // a single array, not GB_ARRAY_Y
)
{ 
    return (GB_phbix_share_to_worker (C, c_which, A, a_which, false)) ;
}

//------------------------------------------------------------------------------
// GB_phbix_view_to: view an array under a different name
//------------------------------------------------------------------------------

GrB_Info GB_phbix_view_to
(
    // input/output:
    GrB_Matrix C,           // matrix that views the array
    // input:
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which       // a single array, not GB_ARRAY_Y
)
{ 
    return (GB_phbix_share_to_worker (C, c_which, A, a_which, true)) ;
}

//------------------------------------------------------------------------------
// GB_phbix_steal_to: move an array to a different name
//------------------------------------------------------------------------------

void GB_phbix_steal_to
(
    // input/output:
    GrB_Matrix C,           // matrix that receives the array
    // input:
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    // input/output:
    GrB_Matrix A,           // matrix that gives it up
    // input:
    GB_arrays a_which       // a single array, not GB_ARRAY_Y
)
{

    ASSERT (GB_IS_ONE_ARRAY (c_which)) ;
    ASSERT (GB_IS_ONE_ARRAY (a_which)) ;
    GB_sptr c = GB_sptr_get (C, c_which) ;
    GB_sptr a = GB_sptr_get (A, a_which) ;
    if (c.p == a.p)
    { 
        // the same array of the same matrix
        return ;
    }

    bool is_32 = GB_phbix_is_32 (A, a_which) ;
    if (GB_sptr_views (a, c))
    { 
        // C keeps its own block; A just lets go of its view
        GB_sptr_drop (a) ;
    }
    else
    { 
        GB_sptr_drop (c) ;
        GB_sptr_move (c, a) ;
    }

    GB_phbix_copy_is_32 (C, c_which, is_32, a_which) ;
}

//------------------------------------------------------------------------------
// GB_phybix_drop: a matrix lets go of some of its arrays
//------------------------------------------------------------------------------

void GB_phybix_drop
(
    // input/output:
    GrB_Matrix C,           // matrix that drops the arrays
    // input:
    GB_arrays which         // any combination of GB_ARRAY_*
)
{
    if (C == NULL)
    { 
        return ;
    }
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if (which & GB_ARRAYS [k])
        { 
            GB_sptr_drop (GB_sptr_get (C, GB_ARRAYS [k])) ;
        }
    }
    if (which & (GB_ARRAY_H | GB_ARRAY_Y))
    { 
        GB_phybix_drop_Y (C) ;
    }
}

//------------------------------------------------------------------------------
// GB_phbix_own: make arrays of a matrix writable in place
//------------------------------------------------------------------------------

GrB_Info GB_phbix_own
(
    // input/output:
    GrB_Matrix C,           // matrix about to be written in place
    // input:
    GB_arrays which,        // any arrays, but not GB_ARRAY_Y
    int nthreads            // # of threads to use for the copies
)
{ 
    return (GB_phbix_own_worker (C, which, true, nthreads)) ;
}

//------------------------------------------------------------------------------
// GB_phbix_own_for_overwrite: the same, discarding the contents
//------------------------------------------------------------------------------

GrB_Info GB_phbix_own_for_overwrite
(
    // input/output:
    GrB_Matrix C,           // matrix about to be overwritten in place
    // input:
    GB_arrays which         // any arrays, but not GB_ARRAY_Y
)
{ 
    return (GB_phbix_own_worker (C, which, false, 1)) ;
}

//------------------------------------------------------------------------------
// GB_phbix_set_arena: move one array of a matrix to another arena
//------------------------------------------------------------------------------

// The reference counter of a block is always in the arena of the block, so a
// shared block cannot be moved: the other matrices that hold it would then
// hold a block in an arena that does not match their mem state.  A copy is
// made instead.

GrB_Info GB_phbix_set_arena
(
    // input/output:
    GrB_Matrix A,           // matrix with the array to move
    // input:
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    int new_arena,          // arena to move it to
    uint64_t n,             // # of bytes to keep
    int nthreads            // # of threads to use for the copy
)
{

    GB_sptr s = GB_sptr_get (A, which) ;
    if ((*(s.p)) == NULL || (*(s.readonly)) ||
        GB_arena (*(s.mem)) == new_arena)
    { 
        // absent, read-only, or already in the new arena
        return (GrB_SUCCESS) ;
    }

    if ((*(s.refs)) == NULL)
    { 
        // A holds the block alone: move it, as GB_set_arena always has
        return (GB_set_arena (s.p, s.mem, new_arena, n, n, nthreads)) ;
    }

    // the block has a reference counter: copy it into the new arena, and let
    // go of the old block (which is freed, with its counter, if A was its last
    // holder)
    ASSERT (n <= GB_memsize (*(s.mem))) ;
    uint64_t p_new_mem = GB_mem (new_arena, 0) ;
    void *p_new = GB_MALLOC_MEMORY (n, sizeof (GB_void), &p_new_mem) ;
    if (p_new == NULL)
    { 
        // out of memory: A is unchanged
        return (GrB_OUT_OF_MEMORY) ;
    }
    GB_BURBLE_MATRIX (A, "(cow copy %s) ",
        GB_ARRAY_NAMES [GB_sptr_index (which)]) ;
    GB_memcpy (p_new, new_arena, *(s.p), GB_arena (*(s.mem)), n, nthreads) ;
    GB_sptr_drop (s) ;
    GB_sptr_set (s, p_new, p_new_mem, false, NULL) ;
    return (GrB_SUCCESS) ;
}

//------------------------------------------------------------------------------
// GB_phbix_snapshot_take / check: catch a write to an unclaimed shared array
//------------------------------------------------------------------------------

#ifdef GB_DEBUG

static uint64_t GB_phbix_hash (const void *block, uint64_t nbytes)
{
    // FNV-1a
    const uint8_t *b = (const uint8_t *) block ;
    uint64_t h = 0xcbf29ce484222325ULL ;
    for (uint64_t k = 0 ; k < nbytes ; k++)
    { 
        h ^= (uint64_t) b [k] ;
        h *= 0x100000001b3ULL ;
    }
    return (h) ;
}

void GB_phbix_snapshot_take
(
    // output:
    GB_phbix_snapshot *snap,
    // input:
    const GrB_Matrix C,     // matrix about to be modified in place
    GB_arrays which         // the arrays claimed with GB_phbix_own
)
{
    memset (snap, 0, sizeof (GB_phbix_snapshot)) ;
    if (C == NULL)
    { 
        return ;
    }
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        GB_arrays a = GB_ARRAYS [k] ;
        if (!(which & a) && GB_phbix_is_shared (C, a))
        { 
            GB_sptr s = GB_sptr_get (C, a) ;
            uint64_t n = GB_phbix_live_bytes (C, a, GB_memsize (*(s.mem))) ;
            snap->block [k] = (*(s.p)) ;
            snap->mem [k] = (*(s.mem)) ;
            snap->nbytes [k] = n ;
            snap->hash [k] = GB_phbix_hash (*(s.p), n) ;
        }
    }
}

void GB_phbix_snapshot_check
(
    // input:
    const GB_phbix_snapshot *snap,
    const GrB_Matrix C      // the same matrix, after the method
)
{
    if (C == NULL)
    { 
        return ;
    }
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        GB_sptr s = GB_sptr_get (C, GB_ARRAYS [k]) ;
        if (snap->block [k] != NULL && snap->block [k] == (*(s.p)) &&
            snap->mem [k] == (*(s.mem)))
        { 
            // the same block is still in C: it must be unchanged
            ASSERT (snap->hash [k] ==
                GB_phbix_hash (*(s.p), snap->nbytes [k])) ;
        }
    }
}

#endif

//------------------------------------------------------------------------------
// GB_phbix_ok: check the reference counters of a matrix
//------------------------------------------------------------------------------

bool GB_phbix_ok
(
    // input:
    const GrB_Matrix A      // matrix to check
)
{
    if (A == NULL)
    { 
        return (true) ;
    }
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        GB_sptr s = GB_sptr_get (A, GB_ARRAYS [k]) ;
        int64_t *refs = GB_refs_load (s.refs) ;
        if (refs == NULL)
        { 
            continue ;
        }
        if ((*(s.p)) == NULL || (*(s.readonly)) || GB_count_load (refs) < 1)
        { 
            // a counter on an absent or read-only array, or a bad count
            return (false) ;
        }
    }
    return (true) ;
}

//------------------------------------------------------------------------------
// GB_phbix_count: the reference count of one array of a matrix
//------------------------------------------------------------------------------

int64_t GB_phbix_count
(
    // input:
    const GrB_Matrix A,     // matrix to query
    GB_arrays which         // a single array, not GB_ARRAY_Y
)
{ 
    GB_sptr s = GB_sptr_get (A, which) ;
    int64_t *refs = GB_refs_load (s.refs) ;
    return ((refs == NULL) ? 0 : GB_count_load (refs)) ;
}

//------------------------------------------------------------------------------
// GB_phbix_is_shared: true if another matrix holds an array of this matrix
//------------------------------------------------------------------------------

// A is only read, so another user thread may be installing a reference counter
// in A at the same time.

bool GB_phbix_is_shared
(
    // input:
    const GrB_Matrix A,     // matrix to query
    GB_arrays which         // any arrays, but not GB_ARRAY_Y
)
{
    ASSERT (A != NULL) ;
    ASSERT ((which & GB_ARRAY_Y) == 0) ;
    for (int k = 0 ; k < GB_NARRAYS ; k++)
    {
        if (which & GB_ARRAYS [k])
        {
            GB_sptr s = GB_sptr_get (A, GB_ARRAYS [k]) ;
            if ((*(s.p)) != NULL && !(*(s.readonly)))
            {
                int64_t *refs = GB_refs_load (s.refs) ;
                if (refs != NULL && GB_count_load (refs) > 1)
                { 
                    return (true) ;
                }
            }
        }
    }
    return (false) ;
}

