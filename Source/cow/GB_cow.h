//------------------------------------------------------------------------------
// GB_cow.h: copy-on-write arrays A->[p,h,b,i,x] and the A->Y hyper_hash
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
//      A->x_refs       its reference counter
//
// An sptr is in one of three states:
//
//      absent      A->x is NULL.  A->x_refs is NULL, or a spare counter that
//                  GB_cow_unload kept for the next GB_cow_adopt, in the arena
//                  given by A->x_mem (with a size of zero).
//      read-only   A->x_shallow is true and A->x_refs is NULL.  The block is
//                  not owned by this matrix.  It is never written, counted,
//                  or freed.  Whoever created the sptr promised that the
//                  block outlives it.
//      counted     A->x_shallow is false, A->x_refs is non-NULL, and
//                  (*A->x_refs) is the number of sptrs that hold the block.
//                  The block may be written in place only if that count is 1.
//                  It is freed, with its counter, when the count reaches zero.
//
// Every block that a matrix holds has a counter, in the arena of the block.
// It is allocated when the matrix takes the block (GB_cow_adopt), or makes a
// copy of it (GB_cow_own, GB_cow_set_arena); a share only increments it.
// GB_cow_unload keeps the counter of the block it hands out as a spare, so
// that an unload followed by a load of a block in the same arena (the same
// one, typically) neither frees nor allocates a counter.
//
// The functions below are the only ones that read or modify a reference
// counter.  A method that writes to an existing array of a matrix in place
// must first call GB_cow_own, naming only the arrays that it writes.

// Thread safety:  the usual rule for GraphBLAS applies.  Many user threads may
// read a matrix at the same time, but a matrix that is being modified must not
// be accessed by any other user thread.  GB_cow_share, GB_cow_view,
// GB_cow_share_to, and GB_cow_view_to only read the source matrix A in this
// sense, and can be used by several threads on the same A at the same time,
// even though they increment the counters of A (atomically).  The counter
// pointers of A do not change while A is only read.  GB_cow_is_shared only
// reads its matrix as well.  All other functions modify their matrices.

#ifndef GB_COW_H
#define GB_COW_H

//------------------------------------------------------------------------------
// Bit mask of the phybix arrays
//------------------------------------------------------------------------------

#define GB_COW_PTR_P      1
#define GB_COW_PTR_H      2
#define GB_COW_PTR_Y      4
#define GB_COW_PTR_B      8
#define GB_COW_PTR_I      16
#define GB_COW_PTR_X      32
#define GB_COW_PTR_PHBIX  59
#define GB_COW_PTR_PHYBIX 63

//------------------------------------------------------------------------------
// a raw C array <-> a matrix
//------------------------------------------------------------------------------

// GB_cow_adopt: the array of C named by 'which' becomes the raw block
// (*ptr), which C then holds alone, with a count of 1.  The prior array of C
// is dropped, so the header of C must be initialized.  (*ptr) is returned as
// NULL so that the caller does not free it.  Nothing is done if C already
// holds the block.  The counter that C gives up by dropping its prior array
// is reused if it is in the arena of the block (a spare left by
// GB_cow_unload, or the counter of a block C held alone); otherwise a counter
// is allocated.  If out of memory, C and (*ptr) are unchanged, and the caller
// still owns the block.  A NULL block leaves the array absent, and cannot
// fail.

GrB_Info GB_cow_adopt
(
    // input/output:
    GrB_Matrix C,           // matrix that adopts the block
    // input:
    int which,              // a single array, not GB_COW_PTR_Y
    // input/output:
    void **ptr,             // the block; set to NULL on output
    // input:
    uint64_t ptr_mem        // size and arena of the block
) ;

// GB_cow_adopt_readonly: adopt but sets readonly flag (cannot be referenced
// or freed)

void GB_cow_adopt_readonly
(
    // input/output:
    GrB_Matrix C,           // matrix that views the block
    // input:
    int which,              // a single array, not GB_COW_PTR_Y
    void *ptr,              // the block
    uint64_t ptr_mem        // size and arena of the block
) ;

// GB_cow_unload: the inverse of GB_cow_adopt.  The array becomes absent in
// C.  A block shared with another matrix is copied first, so the caller can
// free the block it gets (unless it is read-only); if out of memory, C is
// unchanged.  C keeps the counter of the block as a spare, for the next
// GB_cow_adopt.

GrB_Info GB_cow_unload
(
    // input/output:
    GrB_Matrix C,           // matrix to unload the array from
    // input:
    int which,              // a single array, not GB_COW_PTR_Y
    // output:
    void **ptr,             // the block
    uint64_t *ptr_mem,      // size and arena of the block
    bool *readonly          // true if the block is read-only
) ;

//------------------------------------------------------------------------------
// matrix <-> matrix, same array name (any set of arrays per call)
//------------------------------------------------------------------------------

// GB_cow_share: C shares the arrays of A named by 'which'.  No array is
// copied.  The prior arrays of C with those names are dropped.  A read-only
// array of A is read-only in C.  The components that describe each array are
// copied from A to C as well:
//
//      GB_COW_PTR_P:   plen, nvec, nvec_nonempty, p_is_32, and nvals if
//                      A->p exists (A is sparse or hypersparse)
//      GB_COW_PTR_H:   j_is_32
//      GB_COW_PTR_B:   nvals, if A->b exists (A is bitmap)
//      GB_COW_PTR_I:   i_is_32, jumbled, nzombies
//      GB_COW_PTR_X:   type, iso
//
// Only the new hyper_hash (GB_COW_PTR_Y) can fail to be created; if out of
// memory, C is unchanged.

GrB_Info GB_cow_share
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    int which               // any combination of GB_COW_PTR_*
) ;

// GB_cow_view: GB_cow_share for the temporary matrices of a method
// (GB_shallow_copy, GB_shallow_op, GB_transpose, GB_hyper_shallow, ...).

GrB_Info GB_cow_view
(
    // input/output:
    GrB_Matrix C,           // matrix that views the arrays
    // input:
    const GrB_Matrix A,     // matrix that holds the arrays
    int which               // any combination of GB_COW_PTR_*
) ;

// GB_cow_steal: the arrays of A named by 'which' are moved into C.

void GB_cow_steal
(
    // input/output:
    GrB_Matrix C,           // matrix that receives the arrays
    GrB_Matrix A,           // matrix that gives them up
    // input:
    int which               // any combination of GB_COW_PTR_*
) ;

//------------------------------------------------------------------------------
// matrix <-> matrix, different array name (one array per call)
//------------------------------------------------------------------------------

// GB_cow_can_share: true if an array of A can be shared with a matrix whose
// data arena is data_arena, instead of being copied: the array exists, it is
// not read-only (a read-only array has no reference counter), and it is
// already in that arena (a shared block in another arena would only be copied
// later, when GrB_wait moves the arrays of the matrix to its arena).  The
// integer sizes are the caller's to check.

bool GB_cow_can_share
(
    // input:
    const GrB_Matrix A,     // matrix that holds the array
    int a_which,            // a single array, not GB_COW_PTR_Y
    int data_arena          // data arena of the matrix that would share it
) ;

// GB_cow_share_to: the array c_which of C shares the array a_which of A.
// This cannot fail.

void GB_cow_share_to
(
    // input/output:
    GrB_Matrix C,           // matrix that shares the array
    // input:
    int c_which,            // a single array, not GB_COW_PTR_Y
    const GrB_Matrix A,     // matrix that holds the array
    int a_which             // a single array, not GB_COW_PTR_Y
) ;

// GB_cow_view_to: GB_cow_share_to, with the arena rule of GB_cow_view.

void GB_cow_view_to
(
    // input/output:
    GrB_Matrix C,           // matrix that views the array
    // input:
    int c_which,            // a single array, not GB_COW_PTR_Y
    const GrB_Matrix A,     // matrix that holds the array
    int a_which             // a single array, not GB_COW_PTR_Y
) ;

// GB_cow_steal_to: the same, but the array is moved, and becomes absent
// in A.

void GB_cow_steal_to
(
    // input/output:
    GrB_Matrix C,           // matrix that receives the array
    // input:
    int c_which,            // a single array, not GB_COW_PTR_Y
    // input/output:
    GrB_Matrix A,           // matrix that gives it up
    // input:
    int a_which             // a single array, not GB_COW_PTR_Y
) ;

//------------------------------------------------------------------------------
// a single matrix
//------------------------------------------------------------------------------

// GB_cow_drop: C lets go of the arrays named by 'which', which become
// absent.  A block is freed (with its reference counter) if C was the last
// matrix to hold it.  A read-only block is not freed.  A spare counter of an
// absent array is freed.  GB_COW_PTR_Y frees C->Y, and so does GB_COW_PTR_H.
// No other component of C is changed.

void GB_cow_drop
(
    // input/output:
    GrB_Matrix C,           // matrix that drops the arrays
    // input:
    int which               // any combination of GB_COW_PTR_*
) ;

// GB_cow_own: make the arrays of C named by 'which' writable in place.
// Nothing is done for an array that C holds alone.  An array shared with
// another matrix, or a read-only array, is replaced with a copy that C holds
// alone, in C->data_arena, with a new counter, so the raw pointers in C can
// change.  The copy has the size of the original, but only the live part of
// the array is copied, so C->plen, C->nvals, C->iso, C->type, and the integer
// sizes of C must be valid if C->magic is GB_MAGIC (the whole block is copied
// otherwise).
// GB_COW_PTR_Y is not accepted, and C->Y is left alone (a copy of C->h has the
// same content).  If out of memory, C is unchanged.

GrB_Info GB_cow_own
(
    // input/output:
    GrB_Matrix C,           // matrix about to be written in place
    // input:
    int which,              // any arrays, but not GB_COW_PTR_Y
    int nthreads            // # of threads to use for the copies
) ;

// GB_cow_own_for_overwrite: the same as GB_cow_own, for a caller that
// overwrites all of the live part of the named arrays.  Nothing is copied:
// the contents of an array that is replaced are undefined.

GrB_Info GB_cow_own_for_overwrite
(
    // input/output:
    GrB_Matrix C,           // matrix about to be overwritten in place
    // input:
    int which               // any arrays, but not GB_COW_PTR_Y
) ;

// GB_cow_set_arena: move one array of A to another arena, keeping the first
// n bytes (and making the block exactly n bytes in size, as GB_set_arena
// does).  Nothing is done if the array is absent, read-only, or already in
// that arena.  An array that A holds alone is moved with GB_set_arena.  A
// shared array is copied into the new arena, and A drops its reference to the
// old block, which stays with the other matrices that hold it.  Either way,
// the block gets a new counter in the new arena.  If out of memory, A is
// unchanged.

GrB_Info GB_cow_set_arena
(
    // input/output:
    GrB_Matrix A,           // matrix with the array to move
    // input:
    int which,              // a single array, not GB_COW_PTR_Y
    int new_arena,          // arena to move it to
    uint64_t n,             // # of bytes to keep
    int nthreads            // # of threads to use for the copy
) ;

//------------------------------------------------------------------------------
// debugging
//------------------------------------------------------------------------------

#ifdef GB_DEBUG
// GB_cow_snapshot: catch a write to a shared array that was not claimed.
// A method that modifies C in place names the arrays it writes when it calls
// GB_cow_own.  GB_cow_snapshot_take records (by hash) the shared arrays
// of C that it did not name; GB_cow_snapshot_check, called when the method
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
GB_cow_snapshot ;

void GB_cow_snapshot_take
(
    // output:
    GB_cow_snapshot *snap,
    // input:
    const GrB_Matrix C,     // matrix about to be modified in place
    int which               // the arrays claimed with GB_cow_own
) ;

void GB_cow_snapshot_check
(
    // input:
    const GB_cow_snapshot *snap,
    const GrB_Matrix C      // the same matrix, after the method
) ;
#endif

// GB_cow_ok: check the reference counters of A, for GB_matvec_check.  A
// read-only array has no counter, and every other array that exists has one,
// with a count of at least 1.  An absent array may have a spare counter.

bool GB_cow_ok
(
    // input:
    const GrB_Matrix A      // matrix to check
) ;

// GB_cow_count: the reference count of one array of A: 0 if the array is
// absent or read-only.  For diagnostics only.

int64_t GB_cow_count
(
    // input:
    const GrB_Matrix A,     // matrix to query
    int which               // a single array, not GB_COW_PTR_Y
) ;

// GB_cow_is_shared: true if any array of A named by 'which' is also held
// by another matrix (or by another array of A).  For method selection and
// assertions only.  GB_COW_PTR_Y is not accepted.

bool GB_cow_is_shared
(
    // input:
    const GrB_Matrix A,     // matrix to query
    int which               // any arrays, but not GB_COW_PTR_Y
) ;

#endif

