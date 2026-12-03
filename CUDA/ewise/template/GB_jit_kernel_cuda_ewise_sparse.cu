//------------------------------------------------------------------------------
// GraphBLAS/CUDA/template/GB_jit_kernel_cuda_ewise_sparse.cu
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// C = ewise(A,B) kernel on the GPU.   A and B cannot be jumbled on input, and
// C is returned as unjumbled.  No mask is exploited.  A and B are sparse or
// hypersparse.  C is constructed as hypersparse.

// This kernel can handle multiple kinds of methods:

//  (1) eWiseAdd, with GB_SET_UNION 1 and GB_IS_EWISEUNION 0, to compute C=A+B

//  (2) eWiseUnion, with GB_SET_UNION 1 and GB_IS_EWISEUNION 1, to compute
//      C=A+B using the eWiseUnion method.

//  (3) eWiseMult, with GB_SET_INTERSECTION 1, to compute C=eWiseMult(A,op,B).
//      This works for all cases but is efficient only if A and B have about
//      the same number of entries (within a wide factor, say 64).  If nnz(A)
//      << nnz(B) or visa versa, then another kernel will be used to scan the
//      sparser matrix and use binary search on the other.

//  (4) C<M>=A where C is initially empty, and M is structural.  This uses
//      GB_SET_INTERSECTION 1 and GB_IS_MASK_ASSIGN 1, and M is passed in as
//      the B matrix.  If the mask is valued, GB_IS_MASK_VALUED is 1 (0
//      otherwise).  The operator is always 1st_ctype.  As in eWiseMult, this
//      method will be not be used when nnz(A) and nnz(B) differ greatly.
//      Another kernel will be used instead.

//  (5) C<!M>=A, where C is initially empty, and M is structural.  This uses
//      GB_SET_DIFFERENCE 1 and GB_IS_MASK_ASSIGN 1 (computing the set A minus
//      M), and M is passed in as the B matrix.  If the mask is valued,
//      GB_IS_MASK_VALUED is 1 (0 otherwise).  The operator is always
//      1st_ctype.  If nnz(A) << nnz(M), this method is not used; instead,
//      another kernel will scan all of A and use binary search to look up
//      entries in M.

// FIXME: for CUPTI metrics only:
#if ( GB_SET_UNION || GB_SET_EWISEUNION )

    #define GB_cuda_ewise_sparse_phase1 GB_cuda_ewise_union_phase1
    #define GB_cuda_ewise_sparse_phase2 GB_cuda_ewise_union_phase2
    #define GB_cuda_ewise_sparse_phase3 GB_cuda_ewise_union_phase3
    #define GB_cuda_ewise_sparse_phase4 GB_cuda_ewise_union_phase4
    #define GB_cuda_ewise_sparse_phase5 GB_cuda_ewise_union_phase5
    #define GB_cuda_ewise_sparse_phase6 GB_cuda_ewise_union_phase6
    #define GB_cuda_ewise_sparse_phase7 GB_cuda_ewise_union_phase7

#elif ( GB_SET_INTERSECTION  && !GB_IS_MASK_ASSIGN )

    #define GB_cuda_ewise_sparse_phase1 GB_cuda_ewise_emult_phase1
    #define GB_cuda_ewise_sparse_phase2 GB_cuda_ewise_emult_phase2
    #define GB_cuda_ewise_sparse_phase3 GB_cuda_ewise_emult_phase3
    #define GB_cuda_ewise_sparse_phase4 GB_cuda_ewise_emult_phase4
    #define GB_cuda_ewise_sparse_phase5 GB_cuda_ewise_emult_phase5
    #define GB_cuda_ewise_sparse_phase6 GB_cuda_ewise_emult_phase6
    #define GB_cuda_ewise_sparse_phase7 GB_cuda_ewise_emult_phase7

#elif ( GB_SET_INTERSECTION  && GB_IS_MASK_ASSIGN )

    #define GB_cuda_ewise_sparse_phase1 GB_cuda_ewise_mask_phase1
    #define GB_cuda_ewise_sparse_phase2 GB_cuda_ewise_mask_phase2
    #define GB_cuda_ewise_sparse_phase3 GB_cuda_ewise_mask_phase3
    #define GB_cuda_ewise_sparse_phase4 GB_cuda_ewise_mask_phase4
    #define GB_cuda_ewise_sparse_phase5 GB_cuda_ewise_mask_phase5
    #define GB_cuda_ewise_sparse_phase6 GB_cuda_ewise_mask_phase6
    #define GB_cuda_ewise_sparse_phase7 GB_cuda_ewise_mask_phase7

#else

    #define GB_cuda_ewise_sparse_phase1 GB_cuda_ewise_notmask_phase1
    #define GB_cuda_ewise_sparse_phase2 GB_cuda_ewise_notmask_phase2
    #define GB_cuda_ewise_sparse_phase3 GB_cuda_ewise_notmask_phase3
    #define GB_cuda_ewise_sparse_phase4 GB_cuda_ewise_notmask_phase4
    #define GB_cuda_ewise_sparse_phase5 GB_cuda_ewise_notmask_phase5
    #define GB_cuda_ewise_sparse_phase6 GB_cuda_ewise_notmask_phase6
    #define GB_cuda_ewise_sparse_phase7 GB_cuda_ewise_notmask_phase7

#endif

//------------------------------------------------------------------------------

// The column index j of each entry of A and B is not stored.  It is computed on
// demand by the getk method, which uses the small per-slice arrays built in
// phase 1.  This avoids building large Aj and Bj column-index arrays in global
// memory.  (The old phase 1 built the full Aj and Bj arrays; phase 1 now builds
// the small slice arrays instead, and getk does the lookup.)

// phase 1 (GPU): build the small per-slice arrays A_slice_kfirst and
//      B_slice_kfirst.  getk uses these to find the column of any entry.  Each
//      array holds one value per CHUNKSIZE1 entries, so it is a tiny fraction of
//      the size of a full column-index array.

// phase 2 (GPU):  use the merge-path method to find outer tasks for C, each
//      of which are fairly large (16K entries to handle in A and B).  getk
//      supplies the column of each entry during the search.

// phase 3 (GPU): compute the size of the set operator on A and B for each task
//      t of C, where the set operator is UNION for eWiseAdd and eWiseUnion,
//      INTERSECTION for eWiseMult or C<M>=A, or DIFFERENCE for C<!M>=A.  Each
//      task fills shared memory with the (i,j) of its current chunk, using getk,
//      and then merges from shared memory.  Each task C_t is completely
//      independent of other tasks, because of the merge-path construction in
//      phase 2.

// phase 4 (CPU):  compute the cumulative sum of |C_t|.  This gives the total
//      size of C.  Allocate C (Ci, Cj, Cx, each of size cnz).  Cj will be
//      compressed later into Cp and Ch, much like the CUDA builder kernel.

// phase 5 (GPU): same tasks as phase 3, with the same shared-memory fill, but
//      now compute the output matrix C in coordinate form: (i,j,cij), using the
//      merge-path method.  The output of this phase is the final matrix C in
//      sorted coordinate form: Cj, Ci, Cx, of size cnz.

// phases 6 and 7 (GPU):  convert (Cj,Ci,Cx) into the hypersparse form
//      Cp,Ch,Ci,Cx, using templated methods from CUDA/builder

//------------------------------------------------------------------------------

#include "template/GB_cuda_ek_slice.cuh"
#include "template/GB_cuda_tile_sum_uint64.cuh"
#include "template/GB_cuda_threadblock_sum_uint64.cuh"

// FIXME: move these to CUDA/include/GB_cuda_geometry.hpp, and tune them:

// for phase1 (build the per-slice arrays) and getk: size of one ek_slice slice
#define CHUNKSIZE1 256
#define LOG2_CHUNKSIZE1 8

// for phase2, defines the size of the large outer tasks:
#define CHUNKSIZE2 16384
#define LOG2_CHUNKSIZE2 14

// for phase3 and phase5 (computing the set merge):
#define CHUNKSIZE3 1024
#define LOG2_CHUNKSIZE3 10

// for phase1, phase3, and phase5:
// #define BLOCKDIM1 256
#define BLOCKDIM1 32

// for phase2 only: using a single thread per threadblock
#define BLOCKDIM2 32
// wider blocks for phase3 (occupancy)
#define BLOCKDIM3 256
// phase5 uses the same width as phase3, but kept separate so it can be tuned
// independently.  NOTE: phase5's cub::BlockScan MUST use this same width.
#define BLOCKDIM5 BLOCKDIM3

// for phase6 and phase7: (same geometry as the builder kernel)
#define BLOCKDIM6 128
#define CHUNKSIZE6 256
#define LOG2_CHUNKSIZE6 8

#define CHUNK_DELTA_MASK1 (CHUNKSIZE1 - 1)

// Off: A/B prefetch is now done by GB_cuda_matrix_prefetch in the host
// dispatcher (GB_cuda_emult.cpp).  The in-kernel block below is dead and can
// be deleted once the host-side path is verified.
#ifndef GB_MERGE_PREFETCH
#define GB_MERGE_PREFETCH 0
#endif

// A+B: workspace is now plain device memory (cudaMallocAsync), freed stream-
// ordered.  C->p / C->h stay managed (part of the result), freed by GraphBLAS.
#define GB_FREE_WORKSPACE                                       \
{                                                               \
    if (A_slice_kfirst) cudaFreeAsync (A_slice_kfirst, stream) ;\
    if (B_slice_kfirst) cudaFreeAsync (B_slice_kfirst, stream) ;\
    if (Task_Astart) cudaFreeAsync (Task_Astart, stream) ;      \
    if (Task_Bstart) cudaFreeAsync (Task_Bstart, stream) ;      \
    if (Task_Cstart) cudaFreeAsync (Task_Cstart, stream) ;      \
    if (W_0) cudaFreeAsync (W_0, stream) ;                      \
    if (W_6) cudaFreeAsync (W_6, stream) ;                      \
    if (W_7) cudaFreeAsync (W_7, stream) ;                      \
    if (d_total) cudaFreeAsync (d_total, stream) ;              \
    A_slice_kfirst = NULL ; B_slice_kfirst = NULL ;             \
    Task_Astart = NULL ; Task_Bstart = NULL ; Task_Cstart = NULL ;\
    W_0 = NULL ; W_6 = NULL ; W_7 = NULL ; d_total = NULL ;     \
}

#undef  GB_FREE_ALL
#define GB_FREE_ALL                             \
{                                               \
    /* GB_phbix_free (C) is not called; */      \
    /* it is done in the caller if needed */    \
    GB_FREE_WORKSPACE ;                         \
}

//------------------------------------------------------------------------------
// getk: find the vector k that owns entry p (replaces the global Aj/Bj)
//------------------------------------------------------------------------------

// Given an entry at position p, return the vector k that contains it (so that
// Ap [k] <= p < Ap [k+1]).  The caller gets the column index j from k:
// j = k if the matrix is sparse, or j = Ah [k] if it is hypersparse.

// getk reads kfirst and klast from the small per-slice array (built in phase 1),
// computes the slope of the slice, and calls GB_cuda_ek_slice_entry.  It is used
// in place of the old global Aj/Bj arrays: phase 2 calls getk directly, and
// phases 3 and 5 call getk to fill shared memory.

template <typename T> __device__ __inline__ int64_t getk
(
    const int64_t p,              // position of the entry
    const int64_t *Slice_kfirst,  // the small array, size nchunks+1
    const T *Ap,                  // column pointers, size anvec+1
    const int64_t anvec1          // anvec-1
)
{
    int64_t slice  = p >> LOG2_CHUNKSIZE1   ;  // which slice
    int64_t pdelta = p & CHUNK_DELTA_MASK1  ;  // offset in the slice
    int64_t kfirst = Slice_kfirst [slice]   ;
    int64_t klast  = Slice_kfirst [slice+1] ;
    float   slope  = ((float) (klast - kfirst + 1)) / ((float) CHUNKSIZE1) ;

    return (GB_cuda_ek_slice_entry<T> (p, pdelta, Ap, anvec1, kfirst, slope)) ;
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_phase1: build the per-slice arrays for getk
//------------------------------------------------------------------------------

// Phase 1 builds A_slice_kfirst and B_slice_kfirst.  For each slice of
// CHUNKSIZE1 entries, it stores kfirst: the vector k that owns the first entry
// of the slice.  getk later uses these values to look up the column of any
// entry.  Each array holds one value per CHUNKSIZE1 entries (plus a sentinel),
// so it is 1/CHUNKSIZE1 of the size of a full column-index array.

__global__ void GB_cuda_ewise_sparse_phase1
(
    // outputs:
    int64_t *A_slice_kfirst,  // small array for A, size A_slice_nchunks+1
    int64_t *B_slice_kfirst,  // small array for B, size B_slice_nchunks+1
    // inputs:
    int64_t A_slice_nchunks,
    int64_t B_slice_nchunks,
    const GrB_Matrix A,
    const GrB_Matrix B
)
{
    const int64_t anvec = A->nvec ;
    const GB_Ap_TYPE *__restrict__ Ap = (GB_Ap_TYPE *) A->p ;
    const int64_t bnvec = B->nvec ;
    const GB_Bp_TYPE *__restrict__ Bp = (GB_Bp_TYPE *) B->p ;

    // one thread per slice of A.  k is reused as the lower bound of each binary
    // search.  A thread visits its slices in increasing order, so the owning
    // vector k never decreases.  Reusing k makes each search shorter.
    int64_t k = 0 ;
    for (int64_t slice = blockIdx.x * blockDim.x + threadIdx.x ;
            slice < A_slice_nchunks ;
            slice += blockDim.x * gridDim.x)
    {
        int64_t pfirst = slice << LOG2_CHUNKSIZE1 ;  // first entry of the slice
        GB_cuda_ek_slice_search<GB_Ap_TYPE> (&k, Ap, anvec, pfirst) ;
        A_slice_kfirst [slice] = k ;
    }

    // one thread per slice of B
    k = 0 ;
    for (int64_t slice = blockIdx.x * blockDim.x + threadIdx.x ;
            slice < B_slice_nchunks ;
            slice += blockDim.x * gridDim.x)
    {
        int64_t pfirst = slice << LOG2_CHUNKSIZE1 ;  // first entry of the slice
        GB_cuda_ek_slice_search<GB_Bp_TYPE> (&k, Bp, bnvec, pfirst) ;
        B_slice_kfirst [slice] = k ;
    }

    // the sentinel for the last slice
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        A_slice_kfirst [A_slice_nchunks] = anvec ;
        B_slice_kfirst [B_slice_nchunks] = bnvec ;
    }
}

//------------------------------------------------------------------------------
// mergepath: search the diagonal of A and B
//------------------------------------------------------------------------------

// The mergepath method searches the lists Ai,Aj [0:na-1] and Bi,Bj [0:nb-1]
// along the given diagonal (shorthand: A [0:na-1] and B [0:nb-1]).  It
// computes astart and bstart as the first positions in A [astart] and B
// [bstart] to start the merge.

// FUTURE: other uses of mergepath will need a single pair of arrays, Ai and
// Bi, not Aj and Bj.  This template could extend to those cases using a
// template parameter and "if constexpr (...)" to control access to Aj and Bj.
// Then place this method in its own template file, in CUDA/slice/template.

template
<
    typename T,     // integer type to use for scalars (int32_t or int64_t)
    typename T_Ai,  // type of Ai
    typename T_Aj,  // type of Aj
    typename T_Bi,  // type of Bi
    typename T_Bj   // type of Bj
>
__device__ __inline__ void mergepath
(
    // outputs:
    T *astart,      // mergepath results: starting position in A
    T *bstart,      // mergepath results: starting position in B
    // inputs:
    const T na,                     // # of entries in A
    const T nb,                     // # of entries in B
    const T diag,                   // diagonal to search
    const T_Ai *__restrict__ Ai,    // row indices of A
    const T_Aj *__restrict__ Aj,    // col indices of A
    const T_Bi *__restrict__ Bi,    // row indices of B
    const T_Bj *__restrict__ Bj     // col indices of B
)
{

    //--------------------------------------------------------------------------
    // find the range of positions in Ai,Aj to search
    //--------------------------------------------------------------------------

    T amin = GB_IMAX (diag - nb, 0) ;
    T amax = GB_IMIN (diag, na) ;

    //--------------------------------------------------------------------------
    // binary search along the diagonal
    //--------------------------------------------------------------------------

    while (amin < amax)
    {

        //----------------------------------------------------------------------
        // cut the diagonal (amin:amax) in half
        //----------------------------------------------------------------------

        T pA = (amin + amax) >> 1 ;
        T pB = diag - pA - 1 ;

        //----------------------------------------------------------------------
        // compare the entries at A [pA] and B [pB]
        //----------------------------------------------------------------------

        // afirst is true if A [pA] comes before B [pB]
        T_Aj jA = Aj [pA] ;     // col index if A [pA]
        T_Bj jB = Bj [pB] ;     // col index of B [pB]
        T afirst = ((jA < jB) || (jA == jB && Ai [pA] < Bi [pB])) ;

        //----------------------------------------------------------------------
        // if (afirst) amin = pA+1 else amax = pA
        //----------------------------------------------------------------------

        amin = (pA + 1) * (afirst) + amin * (1-afirst) ;
        amax = pA * (1-afirst)     + amax * (afirst) ;
    }

    //--------------------------------------------------------------------------
    // finalize the search
    //--------------------------------------------------------------------------

    (*bstart) = diag - amin ;
    T bprior = (*bstart) - 1 ;
    if ((amin < na) && (bprior >= 0) &&
        (Ai [amin] == Bi [bprior]) && (Aj [amin] == Bj [bprior]))
    {
        // The last entry in B of the prior partition matches the first entry
        // in A of the current partition.  Adjust the partitions by moving the
        // last entry of B in the prior partition (at bstart-1) into this
        // current partition as the first entry in B for this partition
        // (revising bstart).
        (*bstart)-- ;
    }
    (*astart) = amin ;
}

//------------------------------------------------------------------------------
// safe_chunk_diag: how far the merge of one loaded chunk may advance
//------------------------------------------------------------------------------

// The chunk holds na entries of A and nb of B in shared memory (na, nb >= 1).
// Return nab = the number of merge-path diagonals this pass may consume: every
// entry whose key (col,row) is <= the smaller of the two buffer's last keys.
// That prefix is fully present on BOTH sides, so it merges correctly; anything
// larger might pair with a not-yet-loaded entry and is deferred to the next
// pass. nab is always >= 1 (the side with the smaller last key is consumed in
// full), and a leading match is always included (so the old nab==1 stall is
// impossible). Phase 3 and phase 5 call this identically, so their task
// partitions are bit-identical by construction.

template <typename T_Ai, typename T_Aj, typename T_Bi, typename T_Bj>
__device__ __inline__ int safe_chunk_diag
(
    const int na,
    const int nb,
    const T_Ai *__restrict__ Ai_s,
    const T_Aj *__restrict__ Aj_s,
    const T_Bi *__restrict__ Bi_s,
    const T_Bj *__restrict__ Bj_s
)
{

    //--------------------------------------------------------------------------
    // if this is the very last chunk of the entire task, do it all
    //--------------------------------------------------------------------------

    if (na < CHUNKSIZE3 && nb < CHUNKSIZE3)
    {
        return (na + nb) ;
    }

    //--------------------------------------------------------------------------
    // use the smaller of na and nb if it is big enough
    //--------------------------------------------------------------------------

#if 0
    int nab = GB_IMIN (na, nb) ;
    if (nab >= (CHUNKSIZE3 >> 1))
    {
        // This value of nab is safe to use and might give good enough
        // performance if it is not too tiny.  It is smaller than it might be;
        // the binary search below computes the largest valid value of nab.
        // However, this value is a lot quicker to compute than the binary
        // search below.  But in my limited tests, this option doesn't help so
        // it's commented out.
        return (nab) ;
    }
#endif

    //--------------------------------------------------------------------------
    // use a binary search to find the largest nab possible
    //--------------------------------------------------------------------------

    // keys are column-major: (col j, row i); A-first on ties, as in mergepath
    const T_Aj jA = Aj_s [na-1] ;
    const T_Ai iA = Ai_s [na-1] ;
    const T_Bj jB = Bj_s [nb-1] ;
    const T_Bi iB = Bi_s [nb-1] ;
    const bool A_ends_first = (jA < jB) || (jA == jB && iA <= iB) ;

    if (A_ends_first)
    {
        // consume all na of A, plus every B whose key <= key(A[na-1])
        int lo = 0 ;
        int hi = nb ;  // upper_bound of (jA, iA) in B[0:nb-1]
        while (lo < hi)
        {
            int mid  = (lo + hi) >> 1 ;
            #if 0
            if ((Bj_s [mid] < jA) || (Bj_s [mid] == jA && Bi_s [mid] <= iA))
            {
                lo = mid + 1 ;
            }
            else
            {
                hi = mid ;
            }
            #else
            // this is the same thing as above but slightly faster
            const T_Bj jBmid = Bj_s [mid] ;
            int bfirst = ((jBmid < jA) || (jBmid == jA && Bi_s [mid] <= iA)) ;
            lo = (bfirst) * (mid + 1) + (1-bfirst) * (lo) ;
            hi = (1-bfirst) * (mid)   + (bfirst  ) * (hi) ;
            #endif
        }
        return (na + lo) ;
    }
    else
    {
        // compute all nb of B, plus every A whose key <= key(B[nb-1])
        int lo = 0 ;
        int hi = na ;  // upper_bound of (jB, iB) in A[0:na-1]
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1 ;
            #if 0
            if ((Aj_s [mid] < jB) || (Aj_s [mid] == jB && Ai_s [mid] <= iB))
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid ;
            }
            #else
            const T_Aj jAmid = Aj_s [mid] ;
            int afirst = ((jAmid < jB) || (jAmid == jB && Ai_s [mid] <= iB)) ;
            lo = (afirst) * (mid + 1) + (1-afirst) * (lo) ;
            hi = (1-afirst) * (mid)   + (afirst  ) * (hi) ;
            #endif
        }
        return (nb + lo) ;
    }
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_phase2: construct tasks
//------------------------------------------------------------------------------

// This method divides the work to compute C=A+B into large tasks, each of
// which is found via the mergepath method on the coordinate forms of A and B.
// The column of each entry is computed on demand with getk; there are no Aj/Bj
// arrays.  The tasks are later computed using a single threadblock each, in
// subsequent phases.  This kernel launch uses a single thread to compute the
// starting points of a single task.  As a result, there will be a lot of warp
// divergence in this kernel, but very little work is done since the tasks are
// very large.

// This kernel inlines its own copy of the mergepath search so it can call getk
// in place of reading Aj/Bj.  See the FIXME on the mergepath template: the two
// copies can later be merged with an "if constexpr" flag.

// Each large task operates on CHUNKSIZE2 entries in A and B.

__global__ void GB_cuda_ewise_sparse_phase2
(
    // outputs:
    int64_t *__restrict__ Task_Astart,      // array of size # tasks+1
    int64_t *__restrict__ Task_Bstart,      // array of size # tasks+1
    // inputs:
    const int64_t ntasks,                   // # of outer tasks
    const GrB_Matrix A,                          // gives Ap, Ah, Ai, anvec
    const GrB_Matrix B,                          // gives Bp, Bh, Bi, bnvec
    const int64_t *__restrict__ A_slice_kfirst,  // small array for A
    const int64_t *__restrict__ B_slice_kfirst,  // small array for B
    const int64_t anz,
    const int64_t bnz
)
{

    //--------------------------------------------------------------------------
    // get inputs
    //--------------------------------------------------------------------------

    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
    #if GB_A_IS_HYPER
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;
    #endif
    const GB_Ai_TYPE *Ai = (GB_Ai_TYPE *) A->i ;
    const int64_t anvec1 = A->nvec - 1 ;

    const GB_Bp_TYPE *Bp = (GB_Bp_TYPE *) B->p ;
    #if GB_B_IS_HYPER
    const GB_Bj_TYPE *Bh = (GB_Bj_TYPE *) B->h ;
    #endif
    const GB_Bi_TYPE *Bi = (GB_Bi_TYPE *) B->i ;
    const int64_t bnvec1 = B->nvec - 1 ;

    //--------------------------------------------------------------------------
    // iterate through all outer tasks: one thread per task
    //--------------------------------------------------------------------------

    if (threadIdx.x == 0)
    {

        for (int64_t t = blockIdx.x ; t < ntasks ; t += gridDim.x)
        {

            //------------------------------------------------------------------
            // construct the task via mergepath
            //------------------------------------------------------------------

            // compute the starting point of each task using merge-path method

            int64_t diag = t << LOG2_CHUNKSIZE2 ;
            int64_t amin = GB_IMAX (diag - bnz, 0) ;
            int64_t amax = GB_IMIN (diag, anz) ;

            while (amin < amax)
            {
                int64_t pivot = (amin + amax) >> 1 ;
                int64_t pB = diag - pivot - 1 ;

                GB_Ai_TYPE iA = Ai [pivot] ;
                int64_t kA = getk<GB_Ap_TYPE> (pivot, A_slice_kfirst, Ap,
                    anvec1) ;
                GB_Aj_TYPE jA = GBh_A (Ah, kA) ;

                GB_Bi_TYPE iB = Bi [pB] ;
                int64_t kB = getk<GB_Bp_TYPE> (pB, B_slice_kfirst, Bp, bnvec1) ;
                GB_Bj_TYPE jB = GBh_B (Bh, kB) ;

                int64_t afirst = ((jA < jB) || (jA == jB && iA < iB)) ;
                amin = (pivot + 1) * afirst + amin * (1 - afirst) ;
                amax = pivot * (1 - afirst) + amax * afirst ;
            }

            // tie-break: keep a matched pair together across the task boundary
            int64_t astart = amin ;
            int64_t bstart = diag - amin ;
            int64_t bprior = bstart - 1 ;
            if (astart < anz && bprior >= 0)
            {
                GB_Ai_TYPE iA = Ai [astart] ;
                int64_t kA = getk<GB_Ap_TYPE> (astart, A_slice_kfirst, Ap,
                    anvec1) ;
                GB_Aj_TYPE jA = GBh_A (Ah, kA) ;

                GB_Bi_TYPE iB = Bi [bprior] ;
                int64_t kB = getk<GB_Bp_TYPE> (bprior, B_slice_kfirst, Bp,
                    bnvec1) ;
                GB_Bj_TYPE jB = GBh_B (Bh, kB) ;

                if (iA == iB && jA == jB) bstart-- ;
            }

            //------------------------------------------------------------------
            // save the results in global memory
            //------------------------------------------------------------------

            Task_Astart [t] = astart ;
            Task_Bstart [t] = bstart ;
        }

        //----------------------------------------------------------------------
        // sentinel value for the last task
        //----------------------------------------------------------------------

        if (blockIdx.x == 0)
        {
            Task_Astart [ntasks] = anz ;
            Task_Bstart [ntasks] = bnz ;
        }
    }
}

//------------------------------------------------------------------------------
// set_intersection_size: compute intersection of A and B for a single thread
//------------------------------------------------------------------------------

// compute the size of the set intersection of a chunk of Ai,Aj [pa:pa_end-1]
// and Bi,Bj [pb:pb_end-1]

template
<
    typename T_Ai,      // type of Ai_s
    typename T_Aj,      // type of Aj_s
    typename T_Bi,      // type of Bi_s
    typename T_Bj       // type of Bj_s
>
__device__ __inline__ int set_intersection_size
(
    // inputs:
    int pa,
    int pb,
    const int pa_end,
    const int pb_end,
    const T_Ai *__restrict__ Ai_s,
    const T_Aj *__restrict__ Aj_s,
    const T_Bi *__restrict__ Bi_s,
    const T_Bj *__restrict__ Bj_s
    #if GB_IS_MASK_VALUED
    , const bool *__restrict__ Mx_s
    #endif
)
{
    int intersection = 0 ;
    while (pa < pa_end && pb < pb_end)
    {
        // get the two entries to compare: A [pa] and B [pb]
        const GB_Ai_TYPE iA = Ai_s [pa] ;
        const GB_Aj_TYPE jA = Aj_s [pa] ;
        const GB_Bi_TYPE iB = Bi_s [pb] ;
        const GB_Bj_TYPE jB = Bj_s [pb] ;
        // compare the two entries
        int afirst = ((jA < jB) || (jA == jB && iA < iB)) ;
        int amatch = (jA == jB && iA == iB) ;
        // count the size of the intersection
        #if GB_IS_MASK_VALUED
            // The intersection is found where A(i,j) and B(i,j) are both
            // present, and B(i,j) is true.  The same intersection is used
            // for both C<M>=A and C<!M>=A assignments and the mask is valued.
            // The later computations use this intersection differently for
            // the complemented and non-complemented cases.
            intersection += amatch && Mx_s [GB_B_ISO ? 0 : pb] ;
        #else
            // otherwise, simply compute the intersection of the pattern of
            // A and B, for eWiseAdd, eWiseMult, and both masked assignments
            // C<M>=A and C<!M>=A when the mask is structural.
            intersection += amatch ;
        #endif
        // advance pa and pb
        pa += ( afirst || amatch) ;
        pb += (!afirst || amatch) ;
    }
    return (intersection) ;
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_phase3: compute intersection of A and B for each task
//------------------------------------------------------------------------------

// C, A, and B have been split into tasks.  For task t, the entries in A are
// at Ax, Ai [Task_Astart [t] ... Task_Astart [t+1]-1], and in B at
// Bx, Bi [Task_Bstart [t] ... Task_Bstart [t+1]-1].  The column of each entry
// is computed with getk; there are no Aj/Bj arrays.

// Each task is done by a single threadblock.  The threads first fill shared
// memory with the (i,j) of the current chunk (rows copied from global, columns
// from getk), then use the mergepath method to split the work for each thread.

// FIXME: if A and B are disjoint, then Task_Cstart [0..ntasks] can be
// computed as:
//
//      for t = 0 to ntasks-1
//          pA     = Task_Astart [t] ;
//          pA_end = Task_Astart [t+1] ;
//          pB     = Task_Bstart [t] ;
//          pB_end = Task_Bstart [t+1] ;
//          Task_Cstart [t] = (pA_end - pA) + (pB_end - pB) ;
//
// GB_encodify_ewise / enumify_ewise needs to add the A_and_B_disjoint flag
// to exploit this.

__global__ void GB_cuda_ewise_sparse_phase3
(
    // outputs:
    int64_t *Task_Cstart,       // array of size # tasks+1; Task_Cstart [t]
                                // is the size of the set union
                                // of A and B for task t
    // inputs:
    const int64_t *__restrict__ Task_Astart,    // array of size # tasks+1
    const int64_t *__restrict__ Task_Bstart,    // array of size # tasks+1
    const int64_t ntasks,                       // # of outer tasks
    const GrB_Matrix A,                         // gives Ap, Ah, Ai, anvec
    const GrB_Matrix B,                         // gives Bp, Bh, Bi, bnvec
    const int64_t *__restrict__ A_slice_kfirst, // small array for A
    const int64_t *__restrict__ B_slice_kfirst  // small array for B
)
{

    //--------------------------------------------------------------------------
    // shared workspace
    //--------------------------------------------------------------------------

    __shared__ GB_Ai_TYPE Ai_s [CHUNKSIZE3] ;
    __shared__ GB_Aj_TYPE Aj_s [CHUNKSIZE3] ;
    __shared__ GB_Bi_TYPE Bi_s [CHUNKSIZE3] ;
    __shared__ GB_Bj_TYPE Bj_s [CHUNKSIZE3] ;
    #if GB_IS_MASK_VALUED
    __shared__ bool Mx_s [GB_B_ISO ? 1 : CHUNKSIZE3] ;
    #endif

    //--------------------------------------------------------------------------
    // get inputs
    //--------------------------------------------------------------------------

    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
    #if GB_A_IS_HYPER
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;
    #endif
    const GB_Ai_TYPE *Ai = (GB_Ai_TYPE *) A->i ;
    const int64_t anvec1 = A->nvec - 1 ;

    const GB_Bp_TYPE *Bp = (GB_Bp_TYPE *) B->p ;
    #if GB_B_IS_HYPER
    const GB_Bj_TYPE *Bh = (GB_Bj_TYPE *) B->h ;
    #endif
    const GB_Bi_TYPE *Bi = (GB_Bi_TYPE *) B->i ;
    const int64_t bnvec1 = B->nvec - 1 ;

    #if GB_IS_MASK_VALUED
    // the Mask method passes B as both the B input matrix and the mask M, and
    // its values are needed if the mask is valued (instead of structural).
    // GB_M_TYPE must be used, since the FIRST_atype operator causes B to
    // be treated as pattern-only, so GB_B_TYPE is set to void.
    const GB_M_TYPE  *__restrict__ Mx = (GB_M_TYPE  *) B->x ;
    #if GB_B_ISO
    // get the iso value of the mask matrix, typecasting it to boolean.
    // FIXME: this will fail if B is complex (GxB_FC32 or GxB_FC64).
    // FIXME: this will treat a floating point -0.0 differently than the CPU.
    // The code here is correct; the CPU kernels need to be fixed (see issue
    // #465 on the GraphBLAS github repo).
    Mx_s [0] = (bool) Mx [0] ;
    #endif
    #endif

    //--------------------------------------------------------------------------
    // iterate through all outer tasks: one threadblock per task
    //--------------------------------------------------------------------------

    for (int64_t t = blockIdx.x ; t < ntasks ; t += gridDim.x)
    {

        //----------------------------------------------------------------------
        // get the details of this task
        //----------------------------------------------------------------------

        int64_t pA     = Task_Astart [t] ;
        int64_t pA_end = Task_Astart [t+1] ;
        int64_t pB     = Task_Bstart [t] ;
        int64_t pB_end = Task_Bstart [t+1] ;
        uint64_t AB_intersection = 0 ;

        #if GB_SET_UNION
        int64_t AB_size = (pA_end - pA) + (pB_end - pB) ;   // |A_t| + |B_t|
        #elif GB_SET_DIFFERENCE
        int64_t A_size = (pA_end - pA) ;    // |A_t|
        #endif

        //----------------------------------------------------------------------
        // compute the size of the set intersection for this task
        //----------------------------------------------------------------------

        while (pA < pA_end && pB < pB_end)
        {
            //------------------------------------------------------------------
            // get the current chunk
            //------------------------------------------------------------------

            int na = GB_IMIN (pA_end - pA, CHUNKSIZE3) ;
            int nb = GB_IMIN (pB_end - pB, CHUNKSIZE3) ;

            //------------------------------------------------------------------
            // fill shared memory
            //------------------------------------------------------------------

            // wait: the last chunk's readers must finish
            __syncthreads () ;

            // A: rows and columns
            for (int kk = threadIdx.x ; kk < na ; kk += blockDim.x)
            {
                int64_t p = pA + kk ;
                Ai_s [kk] = Ai [p] ;

                int64_t k = getk<GB_Ap_TYPE> (p, A_slice_kfirst, Ap, anvec1) ;
                Aj_s [kk] = GBh_A (Ah, k) ;
            }

            // B: rows and columns
            for (int kk = threadIdx.x ; kk < nb ; kk += blockDim.x)
            {
                int64_t p = pB + kk ;
                Bi_s [kk] = Bi [p] ;

                int64_t k = getk<GB_Bp_TYPE> (p, B_slice_kfirst, Bp, bnvec1) ;
                Bj_s [kk] = GBh_B (Bh, k) ;

                #if ( GB_IS_MASK_VALUED && !GB_B_ISO )
                Mx_s [kk] = (bool) Mx [p] ;
                #endif
            }

            // wait: all writers must finish before the merge reads
            __syncthreads () ;

            int nab = safe_chunk_diag <GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE,
                GB_Bj_TYPE> (na, nb, Ai_s, Aj_s, Bi_s, Bj_s) ;

            // work_per_thread = ceil (nab / blockdim)
            int work_per_thread = GB_ICEIL (nab, blockDim.x) ;
            int diag = GB_IMIN (work_per_thread * threadIdx.x, nab) ;
            int diag_end  = GB_IMIN (diag + work_per_thread, nab) ;
            int diag_last = GB_IMIN (work_per_thread * blockDim.x, nab) ;

            //------------------------------------------------------------------
            // each thread searches for its starting point
            //------------------------------------------------------------------

            int pa, pb ;
            mergepath <int, GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (&pa, &pb, na, nb, diag, Ai_s, Aj_s, Bi_s, Bj_s) ;

            //------------------------------------------------------------------
            // each thread searches for its ending point
            //------------------------------------------------------------------

            int pa_end, pb_end ;
            mergepath <int, GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (&pa_end, &pb_end, na, nb, diag_end, Ai_s, Aj_s, Bi_s, Bj_s) ;

            //------------------------------------------------------------------
            // compute the size of the set intersection
            //------------------------------------------------------------------

            int my_intersection = set_intersection_size
                <GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (pa, pb, pa_end, pb_end, Ai_s, Aj_s, Bi_s, Bj_s
                #if GB_IS_MASK_VALUED
                , Mx_s
                #endif
                ) ;
            AB_intersection += my_intersection ;

            //------------------------------------------------------------------
            // find the last diagonal of the last thread
            //------------------------------------------------------------------

            // All threads find the last diagonal of all threads.
            // Alternatively: the last thread could broadcast pa_end and pb_end
            // of the last thread in the threadblock to the entire threadblock.

            mergepath <int, GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (&pa_end, &pb_end, na, nb, diag_last, Ai_s, Aj_s, Bi_s, Bj_s) ;

            pA += pa_end ;
            pB += pb_end ;
        }

        //----------------------------------------------------------------------
        // compute the size of C for this task
        //----------------------------------------------------------------------

        // all threads cooperate to sum up their AB_intersection, and the
        // result is summed into thread 0
        AB_intersection = GB_cuda_threadblock_sum_uint64 (AB_intersection) ;

        if (threadIdx.x == 0)
        {
            #if GB_SET_UNION
            {
                // |C_t| = |A_t union B_t| = |A_t| + |B_t| - |A_t intersect B_t|
                Task_Cstart [t] = AB_size - AB_intersection ;
            }
            #elif GB_SET_DIFFERENCE
            {
                // |C_t| = |A_t - B_t| = |A_t| - |A_t intersection B_t|
                Task_Cstart [t] = A_size - AB_intersection ;
            }
            #else /* set intersection */
            {
                // |C_t| = |A_t intersection B_t|
                Task_Cstart [t] = AB_intersection ;
            }
            #endif
        }
    }
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_phase5: compute pattern and values of C (coord form)
//------------------------------------------------------------------------------

__global__ void GB_cuda_ewise_sparse_phase5
(
    // outputs:
    GrB_Matrix C,
    GB_Cj_TYPE *Cj,                              // size cnz+1, Cj [-1..cnz-1]
    // inputs:
    const int64_t *__restrict__ Task_Cstart,     // array of size # tasks+1
    const int64_t *__restrict__ Task_Astart,     // array of size # tasks+1
    const int64_t *__restrict__ Task_Bstart,     // array of size # tasks+1
    const int64_t ntasks,                        // # of outer tasks
    const GrB_Matrix A,
    const GrB_Matrix B,
    const int64_t *__restrict__ A_slice_kfirst,  // small array for A
    const int64_t *__restrict__ B_slice_kfirst,  // small array for B
    const void *theta                   // theta scalar for index binary ops
    #if GB_IS_EWISEUNION
    , const GB_X_TYPE alpha_scalar      // alpha scalar, for eWiseUnion
    , const GB_Y_TYPE beta_scalar       // beta scalar, for eWiseUnion
    #endif
)
{

    //--------------------------------------------------------------------------
    // shared workspace
    //--------------------------------------------------------------------------

    __shared__ GB_Ai_TYPE Ai_s [CHUNKSIZE3] ;
    __shared__ GB_Aj_TYPE Aj_s [CHUNKSIZE3] ;
    __shared__ GB_Bi_TYPE Bi_s [CHUNKSIZE3] ;
    __shared__ GB_Bj_TYPE Bj_s [CHUNKSIZE3] ;
    #if GB_IS_MASK_VALUED
    __shared__ bool Mx_s [GB_B_ISO ? 1 : CHUNKSIZE3] ;
    #endif

    // cub::Block* workspace for ExclusiveSum of pc of each thread
    using BlockScan = cub::BlockScan <uint16_t, BLOCKDIM5,
        cub::BLOCK_SCAN_WARP_SCANS> ;
    __shared__ typename BlockScan::TempStorage W ;

    //--------------------------------------------------------------------------
    // get inputs
    //--------------------------------------------------------------------------

    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
    #if GB_A_IS_HYPER
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;
    #endif
    const GB_Ai_TYPE *Ai = (GB_Ai_TYPE *) A->i ;
    const int64_t anvec1 = A->nvec - 1 ;

    const GB_Bp_TYPE *Bp = (GB_Bp_TYPE *) B->p ;
    #if GB_B_IS_HYPER
    const GB_Bj_TYPE *Bh = (GB_Bj_TYPE *) B->h ;
    #endif
    const GB_Bi_TYPE *Bi = (GB_Bi_TYPE *) B->i ;
    const int64_t bnvec1 = B->nvec - 1 ;

    #if !GB_C_ISO
    #if !GB_A_IS_PATTERN
    const GB_A_TYPE  *__restrict__ Ax = (GB_A_TYPE  *) A->x ;
    #endif
    #if !GB_B_IS_PATTERN
    const GB_B_TYPE  *__restrict__ Bx = (GB_B_TYPE  *) B->x ;
    #endif
    GB_C_TYPE  *__restrict__ Cx = (GB_C_TYPE  *) C->x ;
    #endif

    GB_Ci_TYPE *__restrict__ Ci = (GB_Ci_TYPE *) C->i ;

    #if GB_IS_MASK_VALUED
    const GB_M_TYPE  *__restrict__ Mx = (GB_M_TYPE  *) B->x ;
    #if ( GB_IS_MASK_VALUED && GB_B_ISO )
    Mx_s [0] = (bool) Mx [0] ;
    #endif
    #endif

    //--------------------------------------------------------------------------
    // compute the pattern and values of C = A+B
    //--------------------------------------------------------------------------

    for (int64_t t = blockIdx.x ; t < ntasks ; t += gridDim.x)
    {

        //----------------------------------------------------------------------
        // get the details of this task
        //----------------------------------------------------------------------

        int64_t pA     = Task_Astart [t] ;
        int64_t pA_end = Task_Astart [t+1] ;
        int64_t pB     = Task_Bstart [t] ;
        int64_t pB_end = Task_Bstart [t+1] ;
        int64_t pC     = Task_Cstart [t] ;
//      int64_t pC_end = Task_Cstart [t+1] ;        // not needed

        //----------------------------------------------------------------------
        // compute C = A+B for this task, while entries in A and B appear
        //----------------------------------------------------------------------

        while (pA < pA_end && pB < pB_end)
        {

            //------------------------------------------------------------------
            // get the current chunk
            //------------------------------------------------------------------

            // using the same chunksize as phase3
            int na = GB_IMIN (pA_end - pA, CHUNKSIZE3) ;
            int nb = GB_IMIN (pB_end - pB, CHUNKSIZE3) ;

            //------------------------------------------------------------------
            // fill shared memory
            //------------------------------------------------------------------

            // wait: the last chunk's readers must finish
            __syncthreads () ;

            // A: rows and columns
            for (int kk = threadIdx.x ; kk < na ; kk += blockDim.x)
            {
                int64_t p = pA + kk ;
                Ai_s [kk] = Ai [p] ;

                int64_t k = getk<GB_Ap_TYPE> (p, A_slice_kfirst, Ap, anvec1) ;
                Aj_s [kk] = GBh_A (Ah, k) ;
            }

            // B: rows and columns
            for (int kk = threadIdx.x ; kk < nb ; kk += blockDim.x)
            {
                int64_t p = pB + kk ;
                Bi_s [kk] = Bi [p] ;

                int64_t k = getk<GB_Bp_TYPE> (p, B_slice_kfirst, Bp, bnvec1) ;
                Bj_s [kk] = GBh_B (Bh, k) ;

                #if ( GB_IS_MASK_VALUED && !GB_B_ISO )
                Mx_s [kk] = (bool) Mx [p] ;
                #endif
            }

            // wait: all writers must finish before the merge reads
            __syncthreads () ;

            int nab = safe_chunk_diag <GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE,
                GB_Bj_TYPE> (na, nb, Ai_s, Aj_s, Bi_s, Bj_s) ;

            // work_per_thread = ceil (nab / blockdim)
            int work_per_thread = GB_ICEIL (nab, blockDim.x) ;
            int diag = GB_IMIN (work_per_thread * threadIdx.x, nab) ;
            int diag_end  = GB_IMIN (diag + work_per_thread, nab) ;
            int diag_last = GB_IMIN (work_per_thread * blockDim.x, nab) ;

            // get pointers to the current chunk
            GB_Ci_TYPE *Ci_chunk = Ci + pC ;
            GB_Cj_TYPE *Cj_chunk = Cj + pC ;

            #if !GB_C_ISO
            GB_C_TYPE *Cx_chunk = Cx + pC ;

            #if !GB_A_IS_PATTERN
            #if GB_A_ISO
            const GB_A_TYPE *Ax_chunk = Ax ;
            #else
            const GB_A_TYPE *Ax_chunk = Ax + pA ;
            #endif
            #endif

            #if !GB_B_IS_PATTERN
            #if GB_B_ISO
            const GB_B_TYPE *Bx_chunk = Bx ;
            #else
            const GB_B_TYPE *Bx_chunk = Bx + pB ;
            #endif
            #endif

            #endif

            //------------------------------------------------------------------
            // each thread searches for its starting point
            //------------------------------------------------------------------

            int pa, pb ;
            mergepath <int, GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (&pa, &pb, na, nb, diag, Ai_s, Aj_s, Bi_s, Bj_s) ;

            //------------------------------------------------------------------
            // each thread searches for its ending point
            //------------------------------------------------------------------

            int pa_end, pb_end ;
            mergepath <int, GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (&pa_end, &pb_end, na, nb, diag_end, Ai_s, Aj_s, Bi_s, Bj_s) ;

            //------------------------------------------------------------------
            // compute the size of the set intersection (repeat of phase 3)
            //------------------------------------------------------------------

            int my_intersection = set_intersection_size
                <GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (pa, pb, pa_end, pb_end, Ai_s, Aj_s, Bi_s, Bj_s
                #if GB_IS_MASK_VALUED
                , Mx_s
                #endif
                ) ;

            //------------------------------------------------------------------
            // cumulative sum across all threads of the set union
            //------------------------------------------------------------------

            #if GB_SET_UNION
            // This thread's set union is pc = |A| + |B| - |intersection(A,B)|.
            uint16_t pc = (pa_end - pa) + (pb_end - pb) - my_intersection ;
            #elif GB_SET_DIFFERENCE
            // This thread's set difference is pc = |A-B| =
            // |A|- |intersection(A,B)|.
            uint16_t pc = (pa_end - pa) - my_intersection ;
            #else
            // This thread's set intersection is pc = |intersection(A,B)|.
            uint16_t pc = my_intersection ;
            #endif
            uint16_t pc_end ;   // the block aggregate for all threads
            this_thread_block ( ).sync ( ) ;

            // pc is then replaced with a cumulative sum across all threads
            BlockScan (W).ExclusiveSum (pc, pc, pc_end) ;
            this_thread_block ( ).sync ( ) ;

            //------------------------------------------------------------------
            // compute the pattern and values of C for this thread
            //------------------------------------------------------------------

            while (pa < pa_end && pb < pb_end)
            {
                // get the two entries to compare: A [pa] and B [pb]
                GB_Ai_TYPE iA = Ai_s [pa] ;
                GB_Aj_TYPE jA = Aj_s [pa] ;
                GB_Bi_TYPE iB = Bi_s [pb] ;
                GB_Bj_TYPE jB = Bj_s [pb] ;

                // get the mask entry, if needed
                #if GB_IS_MASK_VALUED
                    // mask is valued, get the value of the mask entry,
                    // where the mask matrix M is passed in here as B.
                    bool mij = Mx_s [GB_B_ISO ? 0 : pb] ;
                    #if GB_SET_DIFFERENCE
                    // mask is complemented
                    mij = !mij ;
                    #endif
                #else
                    // mask is structural (unused if not masked assignment)
                    #if GB_SET_DIFFERENCE
                    // mask is complemented
                    #define mij false
                    #else
                    // mask is not complemented
                    #define mij true
                    #endif
                #endif

                // compare the two entries
                int afirst = ((jA < jB) || (jA == jB && iA < iB)) ;
                int amatch = (jA == jB && iA == iB) ;

                if (afirst)
                {
                    // The (i,j) entry is in A but not B
                    // cij = aij + beta for eWiseUnion; cij = aij for eWiseAdd
                    // or C<!M>=A using the 1st_ctype operator (where B is M)
                    #if GB_SET_UNION || GB_SET_DIFFERENCE
                    Ci_chunk [pc] = iA ;
                    Cj_chunk [pc] = jA ;
                    GB_EWISE_AIJ_OP_BETA (Cx_chunk, pc,
                        Ax_chunk, pa, GB_A_ISO, beta_scalar, iA, jA) ;
                    pc++ ;
                    #endif
                    pa++ ;
                }
                else if (!amatch)
                {
                    // The (i,j) entry is in B but not A
                    // cij = alpha + bij for eWiseUnion; cij = bij for eWiseAdd
                    #if GB_SET_UNION
                    Ci_chunk [pc] = iB ;
                    Cj_chunk [pc] = jB ;
                    GB_EWISE_ALPHA_OP_BIJ (Cx_chunk, pc,
                        alpha_scalar, Bx_chunk, pb, GB_B_ISO, iB, jB) ;
                    pc++ ;
                    #endif
                    pb++ ;
                }
                else
                {
                    // The (i,j) entry is in both A and B
                    // cij = aij + bij for eWiseAdd, eWiseUnion, eWiseMult,
                    // and C<M>=A using the 1st_ctype operator (where B is M),
                    // or C<!M>=A when the mask is valued.
                    if (GB_IS_MASK_ASSIGN ? mij :
                            (GB_SET_UNION || GB_SET_INTERSECTION))
                    {
                        Ci_chunk [pc] = iA ;
                        Cj_chunk [pc] = jA ;
                        GB_EWISE_AIJ_OP_BIJ (Cx_chunk, pc,
                            Ax_chunk, pa, GB_A_ISO,
                            Bx_chunk, pb, GB_B_ISO, iA, jA) ;
                        pc++ ;
                    }
                    pa++ ;
                    pb++ ;
                }
            }

            //------------------------------------------------------------------
            // copy any entries that remain in A, which are not in B
            //------------------------------------------------------------------

            #if GB_SET_UNION || GB_SET_DIFFERENCE
            for ( ; pa < pa_end ; pa++, pc++)
            {
                // get the indices of A (i,j)
                GB_Ai_TYPE iA = Ai_s [pa] ;
                GB_Aj_TYPE jA = Aj_s [pa] ;
                // cij = aij + beta for eWiseUnion; cij = aij for eWiseAdd
                // or C<!M>=A using the 1st_ctype operator
                Ci_chunk [pc] = iA ;
                Cj_chunk [pc] = jA ;
                GB_EWISE_AIJ_OP_BETA (Cx_chunk, pc,
                    Ax_chunk, pa, GB_A_ISO, beta_scalar, iA, jA) ;
            }
            #endif

            //------------------------------------------------------------------
            // copy any entries that remain in B, which are not in A
            //------------------------------------------------------------------

            #if GB_SET_UNION
            for ( ; pb < pb_end ; pb++, pc++)
            {
                // get the indices of B (i,j)
                GB_Bi_TYPE iB = Bi_s [pb] ;
                GB_Bj_TYPE jB = Bj_s [pb] ;
                // cij = alpha + bij for eWiseUnion; cij = bij for eWiseAdd
                Ci_chunk [pc] = iB ;
                Cj_chunk [pc] = jB ;
                GB_EWISE_ALPHA_OP_BIJ (Cx_chunk, pc,
                    alpha_scalar, Bx_chunk, pb, GB_B_ISO, iB, jB) ;
            }
            #endif

            //------------------------------------------------------------------
            // find the last diagonal of the last thread
            //------------------------------------------------------------------

            // All threads find the last diagonal of all threads.
            // Alternatively: the last thread could broadcast pa_end and pb_end
            // of the last thread in the threadblock to the entire threadblock.

            mergepath <int, GB_Ai_TYPE, GB_Aj_TYPE, GB_Bi_TYPE, GB_Bj_TYPE>
                (&pa_end, &pb_end, na, nb, diag_last, Ai_s, Aj_s, Bi_s, Bj_s) ;

            // all threads compute the same values of pA, pB, and pC:
            pA += pa_end ;
            pB += pb_end ;
            pC += pc_end ;
        }

        //----------------------------------------------------------------------
        // C = A or C = A+beta for entries remaining in A
        //----------------------------------------------------------------------

        #if GB_SET_UNION || GB_SET_DIFFERENCE
        int64_t pc ;
        for (pA = pA + threadIdx.x, pc = pC + threadIdx.x ;
             pA < pA_end ;
             pA += blockDim.x, pc += blockDim.x)
        {
            // get the indices of A (i,j)
            GB_Ai_TYPE iA = Ai [pA] ;
            int64_t k = getk<GB_Ap_TYPE> (pA, A_slice_kfirst, Ap, anvec1) ;
            GB_Aj_TYPE jA = GBh_A (Ah, k) ;
            // cij = aij + beta for eWiseUnion; cij = aij for eWiseAdd
            // or C<!M>=A using the 1st_ctype operator
            Ci [pc] = iA ;
            Cj [pc] = jA ;
            GB_EWISE_AIJ_OP_BETA (Cx, pc, Ax, pA, GB_A_ISO,
                beta_scalar, iA, jA) ;
        }
        #endif

        //----------------------------------------------------------------------
        // C = B or C = alpha+B for entries remaining in B
        //----------------------------------------------------------------------

        #if GB_SET_UNION
        for (pB = pB + threadIdx.x, pc = pC + threadIdx.x ;
             pB < pB_end ;
             pB += blockDim.x, pc += blockDim.x)
        {
            // get the indices of B (i,j)
            GB_Bi_TYPE iB = Bi [pB] ;
            int64_t k = getk<GB_Bp_TYPE> (pB, B_slice_kfirst, Bp, bnvec1) ;
            GB_Bj_TYPE jB = GBh_B (Bh, k) ;
            // cij = alpha + bij for eWiseUnion; cij = bij for eWiseAdd
            Ci [pc] = iB ;
            Cj [pc] = jB ;
            GB_EWISE_ALPHA_OP_BIJ (Cx, pc, alpha_scalar,
                Bx, pB, GB_B_ISO, iB, jB) ;
        }
        #endif
    }
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_phase6: find leading entries in Cj
//------------------------------------------------------------------------------

#include "template/GB_cuda_construct_JDelta.cuh"

#define ITEMS_PER_THREAD6 ( CHUNKSIZE6 / BLOCKDIM6 )

__global__ void GB_cuda_ewise_sparse_phase6
(
    // outputs:
    uint16_t *JDelta,           // size cnz+1, in JDelta [-1..cnz-1]
    GB_Cp_TYPE *JDeltaSum,      // size nchunks_in_C+2
    // inputs, not modified, except for Cj [-1] sentinel value:
    GB_Cj_TYPE *Cj,             // size cnz+1: Cj [-1..cnz-1]
    int64_t cnz,                // # of entries in Cj
    int64_t nchunks_in_C        // # of chunks in Cj
)
{

    auto unload_Cj = [](GB_Cj_TYPE *Cj, int64_t p)
    {
        return (Cj [p]) ;
    } ;

    GB_cuda_construct_JDelta
    <
        GB_Cp_TYPE,         // type of JDeltasum
        GB_Cj_TYPE,         // type of Cj
        CHUNKSIZE6,         // size of each chunk
        LOG2_CHUNKSIZE6,    // log2 (chunksize)
        BLOCKDIM6,          // blockdim of kernel launch
        ITEMS_PER_THREAD6   // # of items per thread (chunksize/blockdim)
    >
        (JDelta, JDeltaSum, Cj, cnz, nchunks_in_C, unload_Cj) ;
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_phase7: construct Cp and Ch
//------------------------------------------------------------------------------

// This phase is skipped if C->vdim is 1.

#include "template/GB_cuda_construct_Cphix.cuh"

__global__ void GB_cuda_ewise_sparse_phase7
(
    // outputs
    GrB_Matrix C,
    // inputs, not modified:
    uint16_t *JDelta,       // size nvals+1, in JDelta [-1..nvals-1]
    GB_Cp_TYPE *JDeltaSum,  // size nchunks+1
    GB_Cj_TYPE *Cj,         // size nvals+1: Key_out [-1 ... nvals-1]
    int64_t nvals,          // # of entries in C
    int64_t nchunks         // # of chunks to build C
)
{

    auto unload_Ci = [](GB_Cj_TYPE *Cj, int64_t p)
    {
        // unused
        return (0) ;
    } ;

    auto unload_Cj = [](GB_Cj_TYPE *Cj, int64_t p)
    {
        // j = Cj [p]
        return (Cj [p]) ;
    } ;

    auto unload_Cx = [](void *Sx, int64_t p)
    {
        // unused
        return (0) ;
    } ;

    GB_cuda_construct_Cphix
    <
        GB_Cp_TYPE,             // type of C->p
        GB_Cj_TYPE,             // type of C->h
        GB_Ci_TYPE,             // type of C->i
        GB_Cj_TYPE,             // type of Cj workspace
        void,                   // type of Cx, not used
        void,                   // type of Sx, not used
        CHUNKSIZE6,             // chunksize for work done by a threadblock
        LOG2_CHUNKSIZE6,        // log2 (chunksize)
        true,                   // C is a matrix; construct C->h
        false,                  // C->i is not constructed
        false                   // C->x is not constructed
    >
        (C, JDelta, JDeltaSum, Cj, NULL, nvals, nchunks,
            unload_Ci, unload_Cj, unload_Cx) ;
}

//------------------------------------------------------------------------------
//------------------------------------------------------------------------------
// GB_cuda_ewise_sparse_escan: single-thread exclusive prefix sum, on the device
//------------------------------------------------------------------------------

// A+B: replaces the two host cumsum loops (phase 4 over Task_Cstart, phase 7
// prologue over JDeltaSum -- the source flags "do it on the GPU?").  X holds
// per-task / per-chunk counts; on return X[i] is the exclusive prefix, X[n] =
// *total = sum.  Keeps the small offset arrays device-resident (no round trip);
// only the scalar *total is copied back, to size C.

template <typename T>
__global__ void GB_cuda_ewise_sparse_escan (T *X, int64_t n, int64_t *total)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int64_t sum = 0 ;
        for (int64_t i = 0 ; i < n ; i++)
        {
            int64_t s = (int64_t) X [i] ;
            X [i] = (T) sum ;
            sum += s ;
        }
        X [n] = (T) sum ;
        *total = sum ;
    }
}

// GB_MERGE_COUT: bulk-prefetch C to the host after it is built (CPU-consumer
// case only); off by default, matching how vssp is benchmarked.
#ifndef GB_MERGE_COUT
#define GB_MERGE_COUT 0
#endif

//------------------------------------------------------------------------------
// cuda_ewise_sparse, host method
//------------------------------------------------------------------------------

extern "C"
{
    GB_JIT_CUDA_KERNEL_EWISE_SPARSE_PROTO (GB_jit_kernel) ;
}

GB_JIT_CUDA_KERNEL_EWISE_SPARSE_PROTO (GB_jit_kernel)
{

    //--------------------------------------------------------------------------
    // get callback functions
    //--------------------------------------------------------------------------

    GB_GET_CALLBACKS ;
    GB_GET_CALLBACK (GB_free_memory) ;
    GB_GET_CALLBACK (GB_malloc_memory) ;
    GB_GET_CALLBACK (GB_bix_alloc) ;

    //--------------------------------------------------------------------------
    // declare workspace
    //--------------------------------------------------------------------------

    GrB_Info info ;
    int data_arena = GxB_NARENAS + device ;
    uint64_t mem = GB_mem (data_arena, 0) ;

    // A+B: GPU-only workspace lives in plain device memory (cudaMallocAsync),
    // never managed, so it never migrates.  Only the output C stays managed.
    int64_t *Task_Astart = NULL ;   // device (GPU-only)
    int64_t *Task_Bstart = NULL ;   // device (GPU-only)
    int64_t *Task_Cstart = NULL ;   // device (GPU-scanned)
    int64_t *A_slice_kfirst = NULL ;   // device (GPU-only)
    int64_t *B_slice_kfirst = NULL ;   // device (GPU-only)
    void *W_0 = NULL ;    // device, size cnz+1     : Cj
    void *W_6 = NULL ;    // device, size nvals+1   : JDelta
    void *W_7 = NULL ;    // device, size nchunks+2 : JDeltaSum (GPU-scanned)
    int64_t *d_total = NULL ;   // device scalar: scan total (cnz / cnvec)

    GB_A_NHELD (anz) ;          // # of entries in A
    GB_B_NHELD (bnz) ;          // # of entries in B

    int64_t A_slice_nchunks = GB_ICEIL (anz, CHUNKSIZE1) ;
    int64_t B_slice_nchunks = GB_ICEIL (bnz, CHUNKSIZE1) ;

    // # of outer tasks to compute all of C=A+B
    // ntasks = ceil ((anz + bnz) / chunksize2
    int64_t ntasks = GB_ICEIL (anz + bnz, CHUNKSIZE2) ;

    CUDA_OK (cudaSetDevice (device)) ;

    // A+B: keep the async-malloc pool resident across calls, so per-call device
    // scratch is a pool hit, not a driver cudaMalloc/cudaFree round-trip.
    {
        cudaMemPool_t mpool ;
        if (cudaDeviceGetDefaultMemPool (&mpool, device) == cudaSuccess)
        {
            uint64_t thresh = UINT64_MAX ;
            cudaMemPoolSetAttribute (mpool,
                cudaMemPoolAttrReleaseThreshold, &thresh) ;
        }
    }

    dim3 grid (gridsz) ;
    dim3 block1 (BLOCKDIM1) ;
    dim3 block2 (BLOCKDIM2) ;
    dim3 block6 (BLOCKDIM6) ;
    dim3 block3 (BLOCKDIM3) ;
    dim3 block5 (BLOCKDIM5) ;

    #if GB_MERGE_PREFETCH
    {
        // migrate A,B to the device up front (resident-page kernel timing)
        cudaMemLocation gpu_loc ;
        gpu_loc.type = cudaMemLocationTypeDevice ;
        gpu_loc.id = device ;
        cudaMemPrefetchAsync (A->i, anz * sizeof (GB_Ai_TYPE),
            gpu_loc, 0, stream) ;
        cudaMemPrefetchAsync (B->i, bnz * sizeof (GB_Bi_TYPE),
            gpu_loc, 0, stream) ;
        cudaMemPrefetchAsync (A->p, (A->nvec + 1) * sizeof (GB_Ap_TYPE),
            gpu_loc, 0, stream) ;
        cudaMemPrefetchAsync (B->p, (B->nvec + 1) * sizeof (GB_Bp_TYPE),
            gpu_loc, 0, stream) ;
        #if !GB_C_ISO
        cudaMemPrefetchAsync (A->x, anz * sizeof (GB_A_TYPE),
            gpu_loc, 0, stream) ;
        #if !GB_IS_MASK_ASSIGN
        cudaMemPrefetchAsync (B->x, bnz * sizeof (GB_B_TYPE),
            gpu_loc, 0, stream) ;
        #endif
        #endif
        #if GB_A_IS_HYPER
        cudaMemPrefetchAsync (A->h, A->nvec * sizeof (GB_Aj_TYPE),
            gpu_loc, 0, stream) ;
        #endif
        #if GB_B_IS_HYPER
        cudaMemPrefetchAsync (B->h, B->nvec * sizeof (GB_Bj_TYPE),
            gpu_loc, 0, stream) ;
        #endif
    }
    #endif

    #if GB_IS_EWISEUNION
    const GB_X_TYPE alpha_scalar = (*((GB_X_TYPE *) alpha_scalar_in)) ;
    const GB_Y_TYPE beta_scalar  = (*((GB_Y_TYPE *) beta_scalar_in )) ;
    #endif

    //--------------------------------------------------------------------------
    // phase 1: build the small slice arrays for getk
    //--------------------------------------------------------------------------

    // GPU-only scratch + the scan scalar: stream-ordered device memory
    CUDA_OK (cudaMallocAsync ((void **) &A_slice_kfirst,
        (A_slice_nchunks + 1) * sizeof (int64_t), stream)) ;
    CUDA_OK (cudaMallocAsync ((void **) &B_slice_kfirst,
        (B_slice_nchunks + 1) * sizeof (int64_t), stream)) ;
    CUDA_OK (cudaMallocAsync ((void **) &d_total, sizeof (int64_t), stream)) ;

    // KERNEL LAUNCH 1: phase1.  No barrier: phase2 is stream-ordered.
    GB_cuda_ewise_sparse_phase1 <<<grid, block1, 0, stream>>>
        (/* outputs: */ A_slice_kfirst, B_slice_kfirst,
         /* inputs:  */ A_slice_nchunks, B_slice_nchunks, A, B) ;
    CUDA_OK (cudaGetLastError ()) ;

    //--------------------------------------------------------------------------
    // phase 2: construct outer tasks
    //--------------------------------------------------------------------------

    CUDA_OK (cudaMallocAsync ((void **) &Task_Astart,
        (ntasks + 1) * sizeof (int64_t), stream)) ;
    CUDA_OK (cudaMallocAsync ((void **) &Task_Bstart,
        (ntasks + 1) * sizeof (int64_t), stream)) ;
    CUDA_OK (cudaMallocAsync ((void **) &Task_Cstart,
        (ntasks + 1) * sizeof (int64_t), stream)) ;

    // KERNEL LAUNCH 2: phase2.  No barrier: phase3 is stream-ordered.
    GB_cuda_ewise_sparse_phase2 <<<grid, block2, 0, stream>>>
        (   // outputs:
            Task_Astart, Task_Bstart,
            // inputs:
            ntasks, A, B, A_slice_kfirst, B_slice_kfirst, anz, bnz) ;
    CUDA_OK (cudaGetLastError ( )) ;

    //--------------------------------------------------------------------------
    // phase3: compute the size of C for each task
    //--------------------------------------------------------------------------

    // KERNEL LAUNCH 3: phase3.  No barrier: phase4 scan is stream-ordered.
    GB_cuda_ewise_sparse_phase3 <<<grid, block3, 0, stream>>>
    (   // outputs:
        Task_Cstart,
        // inputs:
        Task_Astart, Task_Bstart, ntasks, A, B,
        A_slice_kfirst, B_slice_kfirst) ;
    CUDA_OK (cudaGetLastError ( )) ;

    //--------------------------------------------------------------------------
    // phase4 (GPU): exclusive cumsum of size C on-device; only cnz comes back
    //--------------------------------------------------------------------------

    GB_cuda_ewise_sparse_escan<int64_t> <<<1, 1, 0, stream>>>
        (Task_Cstart, ntasks, d_total) ;
    CUDA_OK (cudaGetLastError ( )) ;
    int64_t cnz = 0 ;
    CUDA_OK (cudaMemcpyAsync (&cnz, d_total, sizeof (int64_t),
        cudaMemcpyDeviceToHost, stream)) ;
    CUDA_OK (cudaStreamSynchronize (stream)) ;   // need cnz to size C

    // allocate C->[phix]  (output: managed memory; the host reads it)
    GB_OK (GB_bix_alloc (C, cnz, (C->vdim == 1) ? GxB_SPARSE : GxB_HYPERSPARSE,
        /* bitmap_calloc: */ false, /* numeric: */ true, GB_C_ISO)) ;
    C->nvals = cnz ;
    C->jumbled = false ;

    //--------------------------------------------------------------------------
    // phase5: numerical phase, compute C = A+B in coordinate form
    //--------------------------------------------------------------------------

    // Cj workspace (device, GPU-only), with the Cj [-1] sentinel value
    CUDA_OK (cudaMallocAsync (&W_0, (cnz + 1) * sizeof (GB_Cj_TYPE), stream)) ;
    GB_Cj_TYPE *Cj = ((GB_Cj_TYPE *) W_0) + 1 ;

    // KERNEL LAUNCH 4: phase5.  No barrier: phase6 is stream-ordered.
    GB_cuda_ewise_sparse_phase5 <<<grid, block5, 0, stream>>>
    (
        /* outputs: */ C, Cj,
        /* inputs:  */ Task_Cstart, Task_Astart, Task_Bstart, ntasks,
            A, B, A_slice_kfirst, B_slice_kfirst, theta
            #if GB_IS_EWISEUNION
            , alpha_scalar, beta_scalar
            #endif
            ) ;
    CUDA_OK (cudaGetLastError ( )) ;

    //--------------------------------------------------------------------------
    // phase6: find leading entries of each column of C
    //--------------------------------------------------------------------------

    uint16_t *JDelta = NULL ;
    GB_Cp_TYPE *JDeltaSum = NULL ;
    int64_t nchunks_in_C = GB_ICEIL (cnz, CHUNKSIZE6) ;
    int64_t cnvec = 0 ;

    if (C->vdim == 1)
    {
        // C is a sparse vector
        cnvec = 1 ;
    }
    else
    {
        // device, GPU-only workspace for phases 6 and 7
        CUDA_OK (cudaMallocAsync (&W_6,
            (cnz + 1 + CHUNKSIZE6) * sizeof (uint16_t), stream)) ;
        CUDA_OK (cudaMallocAsync (&W_7,
            (nchunks_in_C + 2) * sizeof (GB_Cp_TYPE), stream)) ;
        // shift by one so the [-1] entry can be used:
        JDelta = ((uint16_t *) W_6) + 1 ;
        JDeltaSum = ((GB_Cp_TYPE *) W_7) + 1 ;

        // KERNEL LAUNCH 5: phase6.  No barrier.
        GB_cuda_ewise_sparse_phase6 <<<grid, block6, 0, stream>>>
            (/* outputs: */ JDelta, JDeltaSum,
             /* inputs:  */ Cj, cnz, nchunks_in_C) ;
        CUDA_OK (cudaGetLastError ( )) ;

        // phase 7 prologue (GPU): exclusive cumsum of JDeltaSum on the device;
        // only cnvec comes back, to size C->p and C->h  (was CPU FIXME loop)
        GB_cuda_ewise_sparse_escan<GB_Cp_TYPE> <<<1, 1, 0, stream>>>
            (JDeltaSum, nchunks_in_C, d_total) ;
        CUDA_OK (cudaGetLastError ( )) ;
        CUDA_OK (cudaMemcpyAsync (&cnvec, d_total, sizeof (int64_t),
            cudaMemcpyDeviceToHost, stream)) ;
        CUDA_OK (cudaStreamSynchronize (stream)) ;   // need cnvec to size Cp/Ch
    }

    //--------------------------------------------------------------------------
    // phase7: construct Cp and Ch
    //--------------------------------------------------------------------------

    // allocate C->p and C->h  (output: managed memory; the host reads them)
    C->p_mem = mem ;
    C->p = GB_MALLOC_MEMORY (cnvec+1, sizeof (GB_Cp_TYPE), &(C->p_mem)) ;
    if (C->vdim == 1)
    {
        // C is a sparse vector
        C->h = NULL ;
        C->plen = 1 ;
    }
    else
    {
        // C is a hypersparse matrix
        C->h_mem = mem ;
        C->h = GB_MALLOC_MEMORY (cnvec, sizeof (GB_Cj_TYPE), &(C->h_mem)) ;
        C->plen = cnvec ;
    }
    if (C->p == NULL || (C->h == NULL && C->vdim != 1))
    {
        // out of memory
        GB_FREE_ALL ;
        return (GrB_OUT_OF_MEMORY) ;
    }

    C->nvec = cnvec ;
    C->nvec_nonempty = cnvec ;

    if (C->vdim == 1)
    {
        // C is a sparse vector
        GB_Cp_TYPE *Cp = (GB_Cp_TYPE *) C->p ;
        Cp [0] = 0 ;
        Cp [1] = cnz ;
    }
    else
    {
        // C is a hypersparse matrix
        // KERNEL LAUNCH 6: phase7.  No barrier here (see final sync below).
        GB_cuda_ewise_sparse_phase7 <<<grid, block6, 0, stream>>>
            (C, JDelta, JDeltaSum, Cj, cnz, nchunks_in_C) ;
        CUDA_OK (cudaGetLastError ( )) ;
    }

    //--------------------------------------------------------------------------
    // C is built on the device: optionally bulk-prefetch it to the host so the
    // caller's read is one transfer, not many demand faults  (CPU consumer)
    //--------------------------------------------------------------------------

    #if GB_MERGE_COUT
    {
        cudaMemLocation cpu_loc ;
        cpu_loc.type = cudaMemLocationTypeHost ;
        cpu_loc.id = 0 ;
        size_t isz = C->i_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
        size_t psz = C->p_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
        size_t jsz = C->j_is_32 ? sizeof (uint32_t) : sizeof (uint64_t) ;
        if (C->i) cudaMemPrefetchAsync (C->i, cnz * isz, cpu_loc, 0, stream) ;
        #if !GB_C_ISO
        if (C->x) cudaMemPrefetchAsync (C->x, cnz * sizeof (GB_C_TYPE),
            cpu_loc, 0, stream) ;
        #endif
        if (C->p) cudaMemPrefetchAsync (C->p, (cnvec + 1) * psz,
            cpu_loc, 0, stream) ;
        if (C->h) cudaMemPrefetchAsync (C->h, cnvec * jsz, cpu_loc, 0, stream) ;
    }
    #endif

    //--------------------------------------------------------------------------
    // one final barrier: C is complete (and host-resident if COUT) on return
    //--------------------------------------------------------------------------

    CUDA_OK (cudaStreamSynchronize (stream)) ;

    C->magic = GB_MAGIC ;
    GB_FREE_WORKSPACE ;
    return (GrB_SUCCESS) ;
}

