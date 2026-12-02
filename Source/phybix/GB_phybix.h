//------------------------------------------------------------------------------
// GB_phybix.h: copy-on-write arrays A->[p,h,b,i,x] and the A->Y hyper_hash
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Each array of a matrix (A->p, A->h, A->b, A->i, and A->x) is held through a
// smart pointer, or "sptr".  An sptr is not a type: it is four components of
// the matrix.  For A->x:
//
//      A->x            the pointer to the block
//      A->x_mem        its size and arena
//      A->x_shallow    true if the block is read-only (to be renamed
//                      x_readonly)
//      A->x_refs       its reference counter, or NULL
//
// An sptr is in one of four states:
//
//      absent      A->x is NULL.
//      read-only   A->x_shallow is true and A->x_refs is NULL.  The block is
//                  not owned by this matrix.  It is never written, counted,
//                  or freed.  Whoever created the sptr promised that the
//                  block outlives it.
//      sole        A->x_shallow is false and A->x_refs is NULL.  The block is
//                  held by this matrix alone.  This is the state of any array
//                  just after it is allocated.
//      counted     A->x_refs is non-NULL, and (*A->x_refs) is the number of
//                  sptrs that hold the block.  The block may be written in
//                  place only if that count is 1.  It is freed when the count
//                  reaches zero.
//
// The functions below are the only ones that read or modify a reference
// counter.  A method that writes to an existing array of a matrix in place
// must first call GB_phbix_own, naming only the arrays that it writes.

// Thread safety:  the usual rule for GraphBLAS applies.  Many user threads may
// read a matrix at the same time, but a matrix that is being modified must not
// be accessed by any other user thread.  GB_phybix_share and
// GB_phbix_share_to only read the source matrix A in this sense, and can be
// used by several threads on the same A at the same time, even though they
// may install a reference counter in A or increment it.  GB_phbix_is_shared
// only reads its matrix as well.  All other functions modify their matrices.

#ifndef GB_PHYBIX_H
#define GB_PHYBIX_H

//------------------------------------------------------------------------------
// GB_arrays: names the arrays of a matrix
//------------------------------------------------------------------------------

typedef enum
{
    GB_ARRAY_P = 1 << 0,      // A->p
    GB_ARRAY_H = 1 << 1,      // A->h
    GB_ARRAY_Y = 1 << 2,      // the A->Y hyper_hash (a matrix, not an array)
    GB_ARRAY_B = 1 << 3,      // A->b
    GB_ARRAY_I = 1 << 4,      // A->i
    GB_ARRAY_X = 1 << 5,      // A->x
    GB_PHBIX = 59,      // the five arrays, without the hyper_hash
    GB_PHYBIX = 63      // all of the above
}
GB_arrays ;

//------------------------------------------------------------------------------
// a raw C array <-> a matrix
//------------------------------------------------------------------------------

// GB_phbix_adopt: the array of C named by 'which' becomes the raw block
// (*ptr), which C then holds alone.  The prior array of C is dropped first, so
// the header of C must be initialized.  (*ptr) is returned as NULL so that the
// caller does not free it.  Nothing is done if C already holds the block.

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
) ;

// GB_phbix_adopt_readonly: adopt but sets readonly flag (cannot be referenced
// or freed)

void GB_phbix_adopt_readonly
(
    // input/output:
    GrB_Matrix C,           // matrix that views the block
    // input:
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    void *ptr,              // the block
    uint64_t ptr_mem        // size and arena of the block
) ;

// GB_phbix_unload: the inverse of GB_phbix_adopt.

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
) ;

//------------------------------------------------------------------------------
// matrix <-> matrix, same array name (any set of arrays per call)
//------------------------------------------------------------------------------

// GB_phybix_share: C shares the arrays of A named by 'which'.  No array is
// copied.  The prior arrays of C with those names are dropped.  A read-only
// array of A is read-only in C.  The components that describe each array are
// copied from A to C as well:
//
//      GB_ARRAY_P:   plen, nvec, nvec_nonempty, p_is_32, and nvals if A->p
//                    exists (A is sparse or hypersparse)
//      GB_ARRAY_H:   j_is_32
//      GB_ARRAY_B:   nvals, if A->b exists (A is bitmap)
//      GB_ARRAY_I:   i_is_32, jumbled, nzombies
//      GB_ARRAY_X:   type, iso

GrB_Info GB_phybix_share
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    GB_arrays which         // any combination of GB_ARRAY_*
) ;

// GB_phybix_view: GB_phybix_share for the temporary matrices of a method
// (GB_shallow_copy, GB_shallow_op, GB_transpose, GB_hyper_shallow, ...).  An
// array of A outside the data arena of C is viewed read-only, not counted, so
// C must not outlive A.  GB_phybix_share counts such an array, which leaves C
// waiting on its arenas (GB_arenas_will_wait): the next wait on C copies the
// array into its arena.  A temporary is read right away, so it would pay that
// copy at once; the read-only view avoids it, as the shallow copies did.  A
// transplant of the temporary into the result copies a read-only array, as it
// always has.  The arrays of C->Y follow the same rule.

GrB_Info GB_phybix_view
(
    // input/output:
    GrB_Matrix C,           // matrix that views the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    GB_arrays which         // any combination of GB_ARRAY_*
) ;

// GB_phybix_steal: the arrays of A named by 'which' are moved into C.

void GB_phybix_steal
(
    // input/output:
    GrB_Matrix C,           // matrix that receives the arrays
    GrB_Matrix A,           // matrix that gives them up
    // input:
    GB_arrays which         // any combination of GB_ARRAY_*
) ;

//------------------------------------------------------------------------------
// matrix <-> matrix, different array name (one array per call)
//------------------------------------------------------------------------------

// GB_phbix_can_share: true if an array of A can be shared with a matrix whose
// data arena is data_arena, instead of being copied: the array exists, it is
// not shallow (a shallow array has no reference counter), and it is already
// in that arena (a shared block in another arena would only be copied later,
// when GrB_wait moves the arrays of the matrix to its arena).  The integer
// sizes are the caller's to check.

bool GB_phbix_can_share
(
    // input:
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which,      // a single array, not GB_ARRAY_Y
    int data_arena          // data arena of the matrix that would share it
) ;

// GB_phbix_share_to: the array c_which of C shares the array a_which of A

GrB_Info GB_phbix_share_to
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the array
    // input:
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which       // a single array, not GB_ARRAY_Y
) ;

// GB_phbix_view_to: GB_phbix_share_to, with the arena rule of GB_phybix_view.

GrB_Info GB_phbix_view_to
(
    // input/output:
    GrB_Matrix C,           // matrix that views the array
    // input:
    GB_arrays c_which,      // a single array, not GB_ARRAY_Y
    const GrB_Matrix A,     // matrix that holds the array
    GB_arrays a_which       // a single array, not GB_ARRAY_Y
) ;

// GB_phbix_steal_to: the same, but the array is moved, and becomes absent
// in A.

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
) ;

//------------------------------------------------------------------------------
// a single matrix
//------------------------------------------------------------------------------

// GB_phybix_drop: C lets go of the arrays named by 'which', which become
// absent.  A block is freed (with its reference counter) if C was the last
// matrix to hold it.  A read-only block is not freed.  GB_ARRAY_Y frees C->Y,
// and so does GB_ARRAY_H.  No other component of C is changed.

void GB_phybix_drop
(
    // input/output:
    GrB_Matrix C,           // matrix that drops the arrays
    // input:
    GB_arrays which         // any combination of GB_ARRAY_*
) ;

// GB_phbix_own: make the arrays of C named by 'which' writable in place.
// Nothing is done for an array that C holds alone.  An array shared with
// another matrix, or a read-only array, is replaced with a copy that C holds
// alone, in C->data_arena, so the raw pointers in C can change.  The copy has
// the size of the original, but only the live part of the array is copied, so
// C->plen, C->nvals, C->iso, C->type, and the integer sizes of C must be
// valid if C->magic is GB_MAGIC (the whole block is copied otherwise).
// GB_ARRAY_Y is not accepted, and C->Y is left alone (a copy of C->h has the
// same content).  If out of memory, C is unchanged.

GrB_Info GB_phbix_own
(
    // input/output:
    GrB_Matrix C,           // matrix about to be written in place
    // input:
    GB_arrays which,        // any arrays, but not GB_ARRAY_Y
    int nthreads            // # of threads to use for the copies
) ;

// GB_phbix_own_for_overwrite: the same as GB_phbix_own, for a caller that
// overwrites all of the live part of the named arrays.  Nothing is copied:
// the contents of an array that is replaced are undefined.

GrB_Info GB_phbix_own_for_overwrite
(
    // input/output:
    GrB_Matrix C,           // matrix about to be overwritten in place
    // input:
    GB_arrays which         // any arrays, but not GB_ARRAY_Y
) ;

// GB_phbix_set_arena: move one array of A to another arena, keeping the first
// n bytes (and making the block exactly n bytes in size, as GB_set_arena
// does).  Nothing is done if the array is absent, read-only, or already in
// that arena.  An array that A holds alone is moved with GB_set_arena.  A
// shared array is copied into the new arena, and A drops its reference to the
// old block, which stays with the other matrices that hold it.  If out of
// memory, A is unchanged.

GrB_Info GB_phbix_set_arena
(
    // input/output:
    GrB_Matrix A,           // matrix with the array to move
    // input:
    GB_arrays which,        // a single array, not GB_ARRAY_Y
    int new_arena,          // arena to move it to
    uint64_t n,             // # of bytes to keep
    int nthreads            // # of threads to use for the copy
) ;

//------------------------------------------------------------------------------
// debugging
//------------------------------------------------------------------------------

#ifdef GB_DEBUG
// GB_phbix_snapshot: catch a write to a shared array that was not claimed.
// A method that modifies C in place names the arrays it writes when it calls
// GB_phbix_own.  GB_phbix_snapshot_take records (by hash) the shared arrays
// of C that it did not name; GB_phbix_snapshot_check, called when the method
// is done, asserts that each of them is unchanged if it is still in C.  An
// array that was replaced in the meantime (owned, reallocated, or rebuilt) is
// not checked.  Only for GB_DEBUG builds.
typedef struct
{
    const void *block [5] ;     // shared, unclaimed blocks (p,h,b,i,x) or NULL
    uint64_t mem [5] ;          // their mem states
    uint64_t nbytes [5] ;       // # of live bytes of each
    uint64_t hash [5] ;         // hash of the live bytes when recorded
}
GB_phbix_snapshot ;

void GB_phbix_snapshot_take
(
    // output:
    GB_phbix_snapshot *snap,
    // input:
    const GrB_Matrix C,     // matrix about to be modified in place
    GB_arrays which         // the arrays claimed with GB_phbix_own
) ;

void GB_phbix_snapshot_check
(
    // input:
    const GB_phbix_snapshot *snap,
    const GrB_Matrix C      // the same matrix, after the method
) ;
#endif

// GB_phbix_ok: check the reference counters of A, for GB_matvec_check.  A
// read-only array has no counter, a counter belongs to an array that exists,
// and a count is at least 1.

bool GB_phbix_ok
(
    // input:
    const GrB_Matrix A      // matrix to check
) ;

// GB_phbix_count: the reference count of one array of A: 0 if the array has no
// counter (it is absent, read-only, or held by A alone without a counter).
// For diagnostics only.

int64_t GB_phbix_count
(
    // input:
    const GrB_Matrix A,     // matrix to query
    GB_arrays which         // a single array, not GB_ARRAY_Y
) ;

// GB_phbix_is_shared: true if any array of A named by 'which' is also held
// by another matrix (or by another array of A).  For method selection and
// assertions only.  GB_ARRAY_Y is not accepted.

bool GB_phbix_is_shared
(
    // input:
    const GrB_Matrix A,     // matrix to query
    GB_arrays which         // any arrays, but not GB_ARRAY_Y
) ;

#endif

