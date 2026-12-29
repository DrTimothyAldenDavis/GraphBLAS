//------------------------------------------------------------------------------
// GraphBLAS/CUDA/ewise/template/GB_jit_kernel_cuda_ewise_vssp.cu
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Binary-search variant of the eWise kernel, for the skewed case where one
// operand is far sparser than the other (nnz(A) << nnz(B)).  A is the SCANNED
// (sparse) operand; B is the SEARCHED (dense) operand.  For each entry of A we
// recover its column j (getk), locate B(:,j), and binary-search its row in B.

// It serves the two set operations whose output is a subset of A:
//   GB_SET_INTERSECTION : eWiseMult, and C<M>=A  (emit A(i,j) if B(i,j) found)
//   GB_SET_DIFFERENCE   : C<!M>=A, B is mask M   (emit A(i,j) if NOT found)
// It is not used for GB_SET_UNION: there |C| ~ |B|, so a search saves nothing.

// Mask mode (GB_IS_MASK_ASSIGN, kcode GB_JIT_CUDA_KERNEL_MASK_ASSIGN_VSSP):
// C<M>=A or C<!M>=A, where C is initially empty and B is the mask M.  The
// operator is FIRST_atype, so the values of B are not used as an operand.
// For a structural mask, B(i,j) is "found" if it is present.  For a valued
// mask (GB_IS_MASK_VALUED), it is "found" only if it is present and its
// value is nonzero (GB_MCAST); the "NOT found" test of GB_SET_DIFFERENCE
// then gives the correct C<!M>=A.  For C<M>=A.*B, the host first applies
// the mask to the sparser operand with this mode, and then uses the eWiseMult
// mode on the result, so each kernel has only two input matrices.
// GB_VSSP_ZOMBIE does not support the mask mode.

// This kernel mirrors GB_jit_kernel_cuda_ewise_sparse.cu (the merge kernel).
// Phase numbering matches it (phase1, phase3, phase5, phase6, phase7); there
// is no phase2 since the tasks are equal-size slices of A.  The only difference
// from the merge kernel is the inner method: a binary search into B(:,j) rather
// than a merge-path over shared memory.

//   phase 1 : build the A-slice array so getk can recover each A column
//   phase 3 : one block per A-slice; count surviving entries -> |C_t|
//   phase 4 : (host) exclusive cumsum of |C_t|, allocate C
//   phase 5 : same search; pack survivors at Task_Cstart[t] via a BlockScan
//   phase 6 : find leading entries of each column of C
//   phase 7 : construct Cp and Ch

// The "finger": each thread walks a CONTIGUOUS run of A, so a column's rows are
// seen in ascending order.  B(:,j) is looked up once per column and each binary
// search starts at the previous search's position -- shorter searches, and
// B(:,j) stays hot in cache (this removes the deep-column pathology).

// GB_VSSP_ZOMBIE (default 0) uses an alternate single-pass method: C is given
// A's pattern up front and one kernel writes each entry's product, or a zombie
// (~i) on a miss, leaving GrB_wait to drop the zombies.  It wins when most of A
// is found (little waste) and loses when most of A misses (it still processes
// all of A, then pays the zombie removal).  The default multi-phase path, whose
// cost scales with |C| rather than |A|, is the safer general choice; see the
// GB_VSSP_ZOMBIE block below.

#include "template/GB_cuda_ek_slice.cuh"
#include "template/GB_cuda_tile_sum_uint64.cuh"
#include "template/GB_cuda_threadblock_sum_uint64.cuh"

// phase1 + getk: size of one ek_slice slice
#define CHUNKSIZE1 256
#define LOG2_CHUNKSIZE1 8

// FIXME: move these geometries to GB_cuda_geometry.h:

// task size: # of A entries handled by one threadblock (equal slices of A).
// Kept small so there are many tasks (occupancy); the finger in phase3/phase5
// still keeps each thread's few contiguous entries in the same B column
// (cache-hot) and shortens each search.  Tuned on a Tesla T4.
#define CHUNKSIZE2 512
#define LOG2_CHUNKSIZE2 9

// block widths
#define BLOCKDIM1 32
#define BLOCKDIM3 256               // phase3 (count)
#define BLOCKDIM5 BLOCKDIM3         // phase5 (fill); cub::BlockScan uses this

// phase6 and phase7 (same geometry as the builder kernel)
#define BLOCKDIM6 128
#define CHUNKSIZE6 256
#define LOG2_CHUNKSIZE6 8

#define CHUNK_DELTA_MASK1 (CHUNKSIZE1 - 1)

// the workspace arrays are now plain device memory (cudaMallocAsync), so
// they are freed stream-ordered.  C->p / C->h stay in managed memory (part of
// the result) and are freed by GraphBLAS, not here.
#define GB_FREE_WORKSPACE                                       \
{                                                               \
    if (A_slice_kfirst) cudaFreeAsync (A_slice_kfirst, stream) ;\
    if (Task_Cstart) cudaFreeAsync (Task_Cstart, stream) ;      \
    if (W_0) cudaFreeAsync (W_0, stream) ;                      \
    if (W_6) cudaFreeAsync (W_6, stream) ;                      \
    if (W_7) cudaFreeAsync (W_7, stream) ;                      \
    if (d_total) cudaFreeAsync (d_total, stream) ;              \
    if (zcount) cudaFreeAsync (zcount, stream) ;                \
    A_slice_kfirst = NULL ; Task_Cstart = NULL ; d_total = NULL ;\
    zcount = NULL ;                                             \
    W_0 = NULL ; W_6 = NULL ; W_7 = NULL ;                      \
}

#undef  GB_FREE_ALL
#define GB_FREE_ALL     \
{                       \
    GB_FREE_WORKSPACE ; \
}

//------------------------------------------------------------------------------
// getk: find the vector k that owns entry p  (same as the merge kernel)
//------------------------------------------------------------------------------

template <typename T> __device__ __inline__ int64_t getk
(
    const int64_t p,              // position of the entry
    const int64_t *Slice_kfirst,  // the small array, size nchunks+1
    const T *Ap,                  // column pointers, size anvec+1
    const int64_t anvec1          // anvec-1
)
{
    int64_t slice  = p >> LOG2_CHUNKSIZE1 ;
    int64_t pdelta = p & CHUNK_DELTA_MASK1 ;
    int64_t kfirst = Slice_kfirst [slice] ;
    int64_t klast  = Slice_kfirst [slice+1] ;
    float   slope  = ((float) (klast - kfirst + 1)) / ((float) CHUNKSIZE1) ;

    return (GB_cuda_ek_slice_entry<T> (p, pdelta, Ap, anvec1, kfirst, slope)) ;
}

//------------------------------------------------------------------------------
// vssp_find: binary-search row i in Bi [*lo .. pB_end-1]
//------------------------------------------------------------------------------

// Returns true if found, with *lo left at the match; otherwise *lo is the
// insertion point.  *lo is the carried "finger": a lower bound from the
// previous search in the same B column (rows ascend, so the match only moves
// right).  Safe when *lo >= pB_end.

__device__ __inline__ bool vssp_find
(
    const int64_t i,
    const GB_Bi_TYPE *__restrict__ Bi,
    int64_t *lo,
    const int64_t pB_end
)
{
    int64_t pleft = *lo ;
    int64_t pright = pB_end - 1 ;
    bool found = GB_binary_search (i, Bi, GB_Bi_IS_32, &pleft, &pright) ;
    *lo = pleft ;
    return (found) ;
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_vssp_phase1: build the A-slice array for getk  (A only)
//------------------------------------------------------------------------------

__global__ void GB_cuda_ewise_vssp_phase1
(
    int64_t *A_slice_kfirst,        // out: size A_slice_nchunks+1
    int64_t A_slice_nchunks,        // in
    const GrB_Matrix A
)
{
    const int64_t anvec = A->nvec ;
    const GB_Ap_TYPE *__restrict__ Ap = (GB_Ap_TYPE *) A->p ;

    // one thread per slice of A; k never decreases, so each search is short
    int64_t k = 0 ;
    for (int64_t slice = blockIdx.x * blockDim.x + threadIdx.x ;
            slice < A_slice_nchunks ;
            slice += blockDim.x * gridDim.x)
    {
        int64_t pfirst = slice << LOG2_CHUNKSIZE1 ;
        GB_cuda_ek_slice_search<GB_Ap_TYPE> (&k, Ap, anvec, pfirst) ;
        A_slice_kfirst [slice] = k ;
    }

    // sentinel for the last slice
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        A_slice_kfirst [A_slice_nchunks] = anvec ;
    }
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_vssp_phase3: compute the size of C for each task  (|C_t|)
//------------------------------------------------------------------------------

__global__ void GB_cuda_ewise_vssp_phase3
(
    // outputs:
    int64_t *Task_Cstart,       // size ntasks+1; Task_Cstart [t] = |C_t|
    // inputs:
    const int64_t ntasks,
    const int64_t anz,
    const GrB_Matrix A,
    const GrB_Matrix B,
    const int64_t *__restrict__ A_slice_kfirst
)
{
    // inputs derived from A  (as in the merge kernel)
    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;    // NULL if sparse
    const GB_Ai_TYPE *Ai = (GB_Ai_TYPE *) A->i ;
    const int64_t anvec1 = A->nvec - 1 ;

    // inputs derived from B  (plus hyper-hash fields, as in dot3 vssp)
    const GB_Bp_TYPE *Bp = (GB_Bp_TYPE *) B->p ;
    const GB_Bi_TYPE *Bi = (GB_Bi_TYPE *) B->i ;
    #if GB_B_IS_HYPER
    const GB_Bj_TYPE *Bh = (GB_Bj_TYPE *) B->h ;
    const int64_t bnvec = B->nvec ;
    const void *B_Yp = (void *) ((B->Y == NULL) ? NULL : B->Y->p) ;
    const void *B_Yi = (void *) ((B->Y == NULL) ? NULL : B->Y->i) ;
    const void *B_Yx = (void *) ((B->Y == NULL) ? NULL : B->Y->x) ;
    const int64_t B_hash_bits = (B->Y == NULL) ? 0 : (B->Y->vdim - 1) ;
    #endif

    // values of the mask (B is the mask M for C<M>=A with a valued mask);
    // GB_M_TYPE is used since GB_B_TYPE is void for the FIRST operator
    #if GB_IS_MASK_VALUED
    const GB_M_TYPE *__restrict__ Mx = (GB_M_TYPE *) B->x ;
    #endif

    // one threadblock per task; a task is an equal-size slice of A's entries
    for (int64_t t = blockIdx.x ; t < ntasks ; t += gridDim.x)
    {
        int64_t pA     = (int64_t) t << LOG2_CHUNKSIZE2 ;
        int64_t pA_end = GB_IMIN (pA + CHUNKSIZE2, anz) ;
        uint64_t AB_intersection = 0 ;

        // each thread walks a CONTIGUOUS sub-run of this task, so consecutive A
        // entries in the same column are seen in ascending row order.  B(:,j)
        // looked up once per column, and each binary search starts at the prior
        // search's position (the "finger"): the rows ascend, so the match can
        // only move to the right.
        int n      = (int) (pA_end - pA) ;
        int run    = GB_ICEIL (n, blockDim.x) ;
        int qstart = threadIdx.x * run ;
        int qend   = GB_IMIN (qstart + run, n) ;

        int64_t last_j = -1 ;           // column currently loaded
        int64_t pB = 0, pB_end = 0 ;    // B(:,last_j) range
        int64_t lo = 0 ;                // finger: lower bound of next search

        for (int q = qstart ; q < qend ; q++)
        {
            int64_t p  = pA + q ;
            int64_t iA = Ai [p] ;
            int64_t k  = getk<GB_Ap_TYPE> (p, A_slice_kfirst, Ap, anvec1) ;
            int64_t jA = GB_A_IS_HYPER ? Ah [k] : (int64_t) k ;

            // on a column change, look up B(:,jA) and reset the finger
            if (jA != last_j)
            {
                #if GB_B_IS_HYPER
                GB_hyper_hash_lookup (GB_Bp_IS_32, GB_Bj_IS_32,
                    Bh, bnvec, Bp, B_Yp, B_Yi, B_Yx, B_hash_bits,
                    jA, &pB, &pB_end) ;
                #else
                pB     = Bp [jA] ;
                pB_end = Bp [jA+1] ;
                #endif
                last_j = jA ;
                lo = pB ;
            }

            // fingered binary search for row iA in B(:,j)
            bool found = vssp_find (iA, Bi, &lo, pB_end) ;
            #if GB_IS_MASK_VALUED
            found = found && GB_MCAST (Mx, (GB_B_ISO ? 0 : lo), 0) ;
            #endif

            #if GB_SET_INTERSECTION
            AB_intersection += (found) ;
            #elif GB_SET_DIFFERENCE
            AB_intersection += (!found) ;
            #endif
        }

        // reduce the block's counts into thread 0
        AB_intersection = GB_cuda_threadblock_sum_uint64 (AB_intersection) ;
        if (threadIdx.x == 0)
        {
            Task_Cstart [t] = AB_intersection ;
        }
    }
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_vssp_phase5: compute pattern and values of C (coordinate form)
//------------------------------------------------------------------------------

__global__ void GB_cuda_ewise_vssp_phase5
(
    // outputs:
    GrB_Matrix C,
    GB_Cj_TYPE *Cj,                             // size cnz+1, Cj [-1..cnz-1]
    // inputs:
    const int64_t *__restrict__ Task_Cstart,    // size ntasks+1 (output bases)
    const int64_t ntasks,
    const int64_t anz,
    const GrB_Matrix A,
    const GrB_Matrix B,
    const int64_t *__restrict__ A_slice_kfirst,
    const void *theta
)
{
    // inputs derived from A  (as in the merge kernel)
    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;    // NULL if sparse
    const GB_Ai_TYPE *Ai = (GB_Ai_TYPE *) A->i ;
    const int64_t anvec1 = A->nvec - 1 ;

    // inputs derived from B  (plus hyper-hash fields, as in dot3 vssp)
    const GB_Bp_TYPE *Bp = (GB_Bp_TYPE *) B->p ;
    const GB_Bi_TYPE *Bi = (GB_Bi_TYPE *) B->i ;
    #if GB_B_IS_HYPER
    const GB_Bj_TYPE *Bh = (GB_Bj_TYPE *) B->h ;
    const int64_t bnvec = B->nvec ;
    const void *B_Yp = (void *) ((B->Y == NULL) ? NULL : B->Y->p) ;
    const void *B_Yi = (void *) ((B->Y == NULL) ? NULL : B->Y->i) ;
    const void *B_Yx = (void *) ((B->Y == NULL) ? NULL : B->Y->x) ;
    const int64_t B_hash_bits = (B->Y == NULL) ? 0 : (B->Y->vdim - 1) ;
    #endif

    // values of the mask (B is the mask M for C<M>=A with a valued mask);
    // GB_M_TYPE is used since GB_B_TYPE is void for the FIRST operator
    #if GB_IS_MASK_VALUED
    const GB_M_TYPE *__restrict__ Mx = (GB_M_TYPE *) B->x ;
    #endif

    #if !GB_C_ISO
    const GB_A_TYPE *__restrict__ Ax = (GB_A_TYPE *) A->x ;
    #if !GB_IS_MASK_ASSIGN
    const GB_B_TYPE *__restrict__ Bx = (GB_B_TYPE *) B->x ;
    #endif
          GB_C_TYPE *__restrict__ Cx = (GB_C_TYPE *) C->x ;
    #endif
          GB_Ci_TYPE *__restrict__ Ci = (GB_Ci_TYPE *) C->i ;

    // cub::BlockScan workspace for the exclusive sum of per-thread counts
    using BlockScan = cub::BlockScan <uint16_t, BLOCKDIM5,
        cub::BLOCK_SCAN_WARP_SCANS> ;
    __shared__ typename BlockScan::TempStorage W ;

    for (int64_t t = blockIdx.x ; t < ntasks ; t += gridDim.x)
    {
        int64_t pA     = (int64_t) t << LOG2_CHUNKSIZE2 ;
        int64_t pA_end = GB_IMIN (pA + CHUNKSIZE2, anz) ;
        int64_t pC     = Task_Cstart [t] ;      // this task's output base

        // each thread walks a CONTIGUOUS sub-run (see phase3).  Pass 1 counts
        // this thread's survivors with the finger; one BlockScan gives each
        // thread its output base; pass 2 re-walks and writes the survivors.
        int n      = (int) (pA_end - pA) ;
        int run    = GB_ICEIL (n, blockDim.x) ;
        int qstart = threadIdx.x * run ;
        int qend   = GB_IMIN (qstart + run, n) ;

        //----------------------------------------------------------------------
        // pass 1: count the survivors in my run (fingered)
        //----------------------------------------------------------------------

        uint16_t pc = 0 ;
        {
            int64_t last_j = -1, pB = 0, pB_end = 0, lo = 0 ;
            for (int q = qstart ; q < qend ; q++)
            {
                int64_t p  = pA + q ;
                int64_t iA = Ai [p] ;
                int64_t k  = getk<GB_Ap_TYPE> (p, A_slice_kfirst, Ap, anvec1) ;
                int64_t jA = GB_A_IS_HYPER ? Ah [k] : (int64_t) k ;
                if (jA != last_j)
                {
                    #if GB_B_IS_HYPER
                    GB_hyper_hash_lookup (GB_Bp_IS_32, GB_Bj_IS_32,
                        Bh, bnvec, Bp, B_Yp, B_Yi, B_Yx, B_hash_bits,
                        jA, &pB, &pB_end) ;
                    #else
                    pB     = Bp [jA] ;
                    pB_end = Bp [jA+1] ;
                    #endif
                    last_j = jA ;
                    lo = pB ;
                }
                bool found = vssp_find (iA, Bi, &lo, pB_end) ;
                #if GB_IS_MASK_VALUED
                found = found && GB_MCAST (Mx, (GB_B_ISO ? 0 : lo), 0) ;
                #endif

                #if GB_SET_INTERSECTION
                pc += (found) ;
                #elif GB_SET_DIFFERENCE
                pc += (!found) ;
                #endif
            }
        }

        //----------------------------------------------------------------------
        // compaction: my output base within the task
        //----------------------------------------------------------------------

        uint16_t pc_start ;
        this_thread_block ( ).sync ( ) ;
        BlockScan (W).ExclusiveSum (pc, pc_start) ;
        this_thread_block ( ).sync ( ) ;

        //----------------------------------------------------------------------
        // pass 2: re-walk and write my survivors starting at pC + pc_start
        //----------------------------------------------------------------------

        {
            int64_t out = pC + pc_start ;
            int64_t last_j = -1, pB = 0, pB_end = 0, lo = 0 ;
            for (int q = qstart ; q < qend ; q++)
            {
                int64_t p  = pA + q ;
                int64_t iA = Ai [p] ;
                int64_t k  = getk<GB_Ap_TYPE> (p, A_slice_kfirst, Ap, anvec1) ;
                int64_t jA = GB_A_IS_HYPER ? Ah [k] : (int64_t) k ;
                if (jA != last_j)
                {
                    #if GB_B_IS_HYPER
                    GB_hyper_hash_lookup (GB_Bp_IS_32, GB_Bj_IS_32,
                        Bh, bnvec, Bp, B_Yp, B_Yi, B_Yx, B_hash_bits,
                        jA, &pB, &pB_end) ;
                    #else
                    pB     = Bp [jA] ;
                    pB_end = Bp [jA+1] ;
                    #endif
                    last_j = jA ;
                    lo = pB ;
                }
                bool found = vssp_find (iA, Bi, &lo, pB_end) ;
                #if GB_IS_MASK_VALUED
                found = found && GB_MCAST (Mx, (GB_B_ISO ? 0 : lo), 0) ;
                #endif

                int64_t pb = lo ;   // match position (used only if found)
                #if GB_SET_INTERSECTION
                if (found)
                {
                    // C(i,j) = A(i,j) .* B(i,j)  (just A(i,j) for C<M>=A)
                    Ci [out] = iA ;
                    Cj [out] = jA ;
                    GB_EWISE_AIJ_OP_BIJ (Cx, out, Ax, p, GB_A_ISO,
                        Bx, pb, GB_B_ISO, iA, jA) ;
                    out++ ;
                }
                #elif GB_SET_DIFFERENCE
                if (!found)
                {
                    // C(i,j) = A(i,j)  (C<!M>=A; B is the mask, beta unused)
                    Ci [out] = iA ;
                    Cj [out] = jA ;
                    GB_EWISE_AIJ_OP_BETA (Cx, out, Ax, p, GB_A_ISO, 0, iA, jA) ;
                    out++ ;
                }
                #endif
            }
        }
    }
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_vssp_phase6: find leading entries of each column of C
//------------------------------------------------------------------------------

#include "template/GB_cuda_construct_JDelta.cuh"

#define ITEMS_PER_THREAD6 ( CHUNKSIZE6 / BLOCKDIM6 )

__global__ void GB_cuda_ewise_vssp_phase6
(
    // outputs:
    uint16_t *JDelta,           // size cnz+1, in JDelta [-1..cnz-1]
    GB_Cp_TYPE *JDeltaSum,      // size nchunks_in_C+2
    // inputs, not modified, except for Cj [-1] sentinel value:
    GB_Cj_TYPE *Cj,             // size cnz+1: Cj [-1..cnz-1]
    int64_t cnz,
    int64_t nchunks_in_C
)
{
    auto unload_Cj = [](GB_Cj_TYPE *Cj, int64_t p)
    {
        return (Cj [p]) ;
    } ;

    GB_cuda_construct_JDelta
    <
        GB_Cp_TYPE,         // type of JDeltaSum
        GB_Cj_TYPE,         // type of Cj
        CHUNKSIZE6,         // size of each chunk
        LOG2_CHUNKSIZE6,    // log2 (chunksize)
        BLOCKDIM6,          // blockdim of kernel launch
        ITEMS_PER_THREAD6   // # of items per thread (chunksize/blockdim)
    >
        (JDelta, JDeltaSum, Cj, cnz, nchunks_in_C, unload_Cj) ;
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_vssp_phase7: construct Cp and Ch
//------------------------------------------------------------------------------

// This phase is skipped if C->vdim is 1.

#include "template/GB_cuda_construct_Cphix.cuh"

__global__ void GB_cuda_ewise_vssp_phase7
(
    // outputs:
    GrB_Matrix C,
    // inputs, not modified:
    uint16_t *JDelta,       // size nvals+1, in JDelta [-1..nvals-1]
    GB_Cp_TYPE *JDeltaSum,  // size nchunks+1
    GB_Cj_TYPE *Cj,         // size nvals+1: Cj [-1 ... nvals-1]
    int64_t nvals,
    int64_t nchunks
)
{
    auto unload_Ci = [](GB_Cj_TYPE *Cj, int64_t p)
    {
        return (0) ;    // unused
    } ;

    auto unload_Cj = [](GB_Cj_TYPE *Cj, int64_t p)
    {
        return (Cj [p]) ;
    } ;

    auto unload_Cx = [](void *Sx, int64_t p)
    {
        return (0) ;    // unused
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
// GB_cuda_ewise_vssp_escan: single-thread exclusive prefix sum, on the device
//------------------------------------------------------------------------------

// replaces the two host cumsum loops (phase 4 over Task_Cstart, phase 7
// prologue over JDeltaSum).  X[0..n-1] holds per-task / per-chunk counts; on
// return X[i] is the exclusive prefix, X[n] = *total = sum.  Running it on the
// device keeps the small offset arrays resident (no GPU->host->GPU round trip);
// only the scalar *total is copied back, to size C.  n is tiny here (hundreds),
// so a single-thread scan costs microseconds; the win is removing the barrier
// and the migration, not the arithmetic.

template <typename T>
__global__ void GB_cuda_ewise_vssp_escan (T *X, int64_t n, int64_t *total)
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

// GB_VSSP_ZOMBIE: one-pass method.  C gets A's pattern; a single kernel
// searches B and writes the product (live index) or a zombie (~i) for misses;
// GrB_wait removes the zombies.  Replaces the whole multi-phase pipeline.
#ifndef GB_VSSP_ZOMBIE
#define GB_VSSP_ZOMBIE 0
#endif

#if GB_VSSP_ZOMBIE
#if GB_IS_MASK_ASSIGN
#error "GB_VSSP_ZOMBIE does not support C<M>=A"
#endif

//------------------------------------------------------------------------------
// GB_cuda_vssp_copy_Cp: clone A's column structure into C (p, and h if hyper)
//------------------------------------------------------------------------------
// Element-wise typed copy (A->p and C->p may differ in 32/64-bit width).

__global__ void GB_cuda_vssp_copy_Cp (GrB_Matrix C, const GrB_Matrix A)
{
    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
          GB_Cp_TYPE *Cp = (GB_Cp_TYPE *) C->p ;
    const int64_t anvec = A->nvec ;
    for (int64_t k = blockIdx.x*blockDim.x + threadIdx.x ; k <= anvec ;
             k += blockDim.x*gridDim.x)
    {
        Cp [k] = (GB_Cp_TYPE) Ap [k] ;
    }
    #if GB_A_IS_HYPER
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;
          GB_Cj_TYPE *Ch = (GB_Cj_TYPE *) C->h ;
    for (int64_t k = blockIdx.x*blockDim.x + threadIdx.x ; k < anvec ;
             k += blockDim.x*gridDim.x)
    {
        Ch [k] = (GB_Cj_TYPE) Ah [k] ;
    }
    #endif
}

//------------------------------------------------------------------------------
// GB_cuda_ewise_vssp_zphase: one pass, write value-or-zombie
//------------------------------------------------------------------------------
// Same task / contiguous-run / finger layout as phase3, but writes C in A's
// layout: entry p of A -> entry p of C.  Found: product + live index; miss:
// zombie (~i).  Counts zombies (one atomicAdd per block) to set C->nzombies.

__global__ void GB_cuda_ewise_vssp_zphase
(
    GrB_Matrix C,                               // output: C->i, C->x
    const int64_t anz,
    const GrB_Matrix A,
    const GrB_Matrix B,
    const int64_t *__restrict__ A_slice_kfirst,
    const void *theta,
    uint64_t *zcount                            // output: # zombies (atomic)
)
{
    const GB_Ap_TYPE *Ap = (GB_Ap_TYPE *) A->p ;
    const GB_Aj_TYPE *Ah = (GB_Aj_TYPE *) A->h ;
    const GB_Ai_TYPE *Ai = (GB_Ai_TYPE *) A->i ;
    const int64_t anvec1 = A->nvec - 1 ;
    const GB_Bp_TYPE *Bp = (GB_Bp_TYPE *) B->p ;
    const GB_Bi_TYPE *Bi = (GB_Bi_TYPE *) B->i ;
    #if GB_B_IS_HYPER
    const GB_Bj_TYPE *Bh = (GB_Bj_TYPE *) B->h ;
    const int64_t bnvec = B->nvec ;
    const void *B_Yp = (void *) ((B->Y == NULL) ? NULL : B->Y->p) ;
    const void *B_Yi = (void *) ((B->Y == NULL) ? NULL : B->Y->i) ;
    const void *B_Yx = (void *) ((B->Y == NULL) ? NULL : B->Y->x) ;
    const int64_t B_hash_bits = (B->Y == NULL) ? 0 : (B->Y->vdim - 1) ;
    #endif
    #if !GB_C_ISO
    const GB_A_TYPE *__restrict__ Ax = (GB_A_TYPE *) A->x ;
    #if !GB_IS_MASK_ASSIGN
    const GB_B_TYPE *__restrict__ Bx = (GB_B_TYPE *) B->x ;
    #endif
          GB_C_TYPE *__restrict__ Cx = (GB_C_TYPE *) C->x ;
    #endif
    GB_Ci_TYPE *__restrict__ Ci = (GB_Ci_TYPE *) C->i ;

    uint64_t my_z = 0 ;

    const int64_t ntasks = GB_ICEIL (anz, CHUNKSIZE2) ;
    for (int64_t t = blockIdx.x ; t < ntasks ; t += gridDim.x)
    {
        int64_t pA     = (int64_t) t << LOG2_CHUNKSIZE2 ;
        int64_t pA_end = GB_IMIN (pA + CHUNKSIZE2, anz) ;
        int n      = (int) (pA_end - pA) ;
        int run    = GB_ICEIL (n, blockDim.x) ;
        int qstart = threadIdx.x * run ;
        int qend   = GB_IMIN (qstart + run, n) ;

        int64_t last_j = -1, pB = 0, pB_end = 0, lo = 0 ;
        for (int q = qstart ; q < qend ; q++)
        {
            int64_t p  = pA + q ;
            int64_t iA = Ai [p] ;
            int64_t k  = getk<GB_Ap_TYPE> (p, A_slice_kfirst, Ap, anvec1) ;
            int64_t jA = GB_A_IS_HYPER ? Ah [k] : (int64_t) k ;
            if (jA != last_j)
            {
                #if GB_B_IS_HYPER
                GB_hyper_hash_lookup (GB_Bp_IS_32, GB_Bj_IS_32,
                    Bh, bnvec, Bp, B_Yp, B_Yi, B_Yx, B_hash_bits,
                    jA, &pB, &pB_end) ;
                #else
                pB = Bp [jA] ; pB_end = Bp [jA+1] ;
                #endif
                last_j = jA ; lo = pB ;
            }
            bool found = vssp_find (iA, Bi, &lo, pB_end) ;
            if (found)
            {
                // C(i,j) = A(i,j) .* B(i,j)  (macro is a no-op when C is iso)
                GB_EWISE_AIJ_OP_BIJ (Cx, p, Ax, p, GB_A_ISO,
                    Bx, lo, GB_B_ISO, iA, jA) ;
                Ci [p] = (GB_Ci_TYPE) iA ;
            }
            else
            {
                Ci [p] = (GB_Ci_TYPE) GB_ZOMBIE (iA) ;   // a miss -> zombie
                my_z++ ;
            }
        }
    }
    my_z = GB_cuda_threadblock_sum_uint64 (my_z) ;
    if (threadIdx.x == 0 && my_z > 0)
    {
        atomicAdd ((unsigned long long *) zcount, (unsigned long long) my_z) ;
    }
}

#endif

//------------------------------------------------------------------------------
// cuda_ewise_vssp, host method (issues all phase launches)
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
    GB_GET_CALLBACK (GB_malloc_memory) ;
    GB_GET_CALLBACK (GB_bix_alloc) ;

    // alpha_scalar_in and beta_scalar_in are unused (no set union here)

    //--------------------------------------------------------------------------
    // declare workspace
    //--------------------------------------------------------------------------

    GrB_Info info ;
    int data_arena = GxB_NARENAS + device ;
    uint64_t mem = GB_mem (data_arena, 0) ;

    // GPU-only workspace lives in plain device memory (cudaMallocAsync),
    // never managed, so it never migrates.  Only the output C stays managed.
    int64_t *A_slice_kfirst = NULL ;   // device, size A_slice_nchunks+1
    int64_t *Task_Cstart    = NULL ;   // device, size ntasks+1 (GPU-scanned)
    void *W_0 = NULL ;    // device, size cnz+1       : Cj
    void *W_6 = NULL ;    // device, size nvals+1     : JDelta
    void *W_7 = NULL ;    // device, size nchunks+2   : JDeltaSum (GPU-scanned)
    int64_t *d_total = NULL ;   // device scalar: scan total (cnz / cnvec)
    uint64_t *zcount = NULL ;   // device scalar: # zombies (zombie path)

    GB_A_NHELD (anz) ;          // # of entries in the scanned operand A

    int64_t A_slice_nchunks = GB_ICEIL (anz, CHUNKSIZE1) ;

    // tasks are equal-size slices of A: work ~ |A|, so they balance for free
    int64_t ntasks = GB_ICEIL (anz, CHUNKSIZE2) ;

    CUDA_OK (cudaSetDevice (device)) ;

    // keep the async-malloc pool resident across calls, so per-call device
    // scratch is a pool hit, not a driver cudaMalloc/cudaFree round-trip.
    // Implication: one call's peak scratch (~6-10 bytes per entry of C, plus a
    // few percent of |A|+|B|) then stays reserved on the device between calls,
    // returned to the OS only by cudaMemPoolTrimTo or at process exit.
    {
        cudaMemPool_t mpool ;
        if (cudaDeviceGetMemPool (&mpool, device) == cudaSuccess)
        {
            uint64_t thresh = UINT64_MAX ;
            cudaMemPoolSetAttribute (mpool,
                cudaMemPoolAttrReleaseThreshold, &thresh) ;
        }
    }

    dim3 grid (gridsz) ;
    dim3 block1 (BLOCKDIM1) ;
    dim3 block3 (BLOCKDIM3) ;
    dim3 block5 (BLOCKDIM5) ;
    dim3 block6 (BLOCKDIM6) ;

    // A and B are prefetched to the device by GB_cuda_matrix_prefetch, in the
    // host dispatcher (GB_cuda_emult.cpp), before this kernel is launched.

    //--------------------------------------------------------------------------
    // phase 1: build the A-slice array for getk  (both paths need it; B none)
    //--------------------------------------------------------------------------

    CUDA_OK (cudaMallocAsync ((void **) &A_slice_kfirst,
        (A_slice_nchunks + 1) * sizeof (int64_t), stream)) ;
    GB_cuda_ewise_vssp_phase1 <<<grid, block1, 0, stream>>>
        (A_slice_kfirst, A_slice_nchunks, A) ;
    CUDA_OK (cudaGetLastError ()) ;

    #if GB_VSSP_ZOMBIE
    {
        //----------------------------------------------------------------------
        // one-pass zombie method (C = pattern of A; miss -> zombie)
        //----------------------------------------------------------------------

        // zombie-count scalar
        CUDA_OK (cudaMallocAsync ((void **) &zcount, sizeof (uint64_t),
            stream)) ;
        CUDA_OK (cudaMemsetAsync (zcount, 0, sizeof (uint64_t), stream)) ;

        // C := pattern of A: over-allocate i,x to anz (no cnz, no size-sync)
        GB_OK (GB_bix_alloc (C, anz,
            GB_A_IS_HYPER ? GxB_HYPERSPARSE : GxB_SPARSE,
            /* bitmap_calloc: */ false, /* numeric: */ true, GB_C_ISO)) ;
        C->p_mem = mem ;
        C->p = GB_MALLOC_MEMORY (A->nvec + 1, sizeof (GB_Cp_TYPE),
            &(C->p_mem)) ;
        #if GB_A_IS_HYPER
        C->h_mem = mem ;
        C->h = GB_MALLOC_MEMORY (A->nvec, sizeof (GB_Cj_TYPE), &(C->h_mem)) ;
        #else
        C->h = NULL ;
        #endif
        if (C->p == NULL || (GB_A_IS_HYPER && C->h == NULL))
        {
            GB_FREE_ALL ;
            return (GrB_OUT_OF_MEMORY) ;
        }
        C->nvec = A->nvec ;
        C->plen = A->nvec ;

        // clone A's column structure into C.  Same pointer/hyperlist widths
        // (the common case) -> bulk device-to-device memcpy; a width change
        // falls back to the element-wise cast kernel.
        #if (GB_Ap_BITS == GB_Cp_BITS) && \
            (!GB_A_IS_HYPER || (GB_Aj_BITS == GB_Cj_BITS))
        CUDA_OK (cudaMemcpyAsync (C->p, A->p,
            (A->nvec + 1) * sizeof (GB_Cp_TYPE), cudaMemcpyDefault, stream)) ;
        #if GB_A_IS_HYPER
        CUDA_OK (cudaMemcpyAsync (C->h, A->h,
            A->nvec * sizeof (GB_Cj_TYPE), cudaMemcpyDefault, stream)) ;
        #endif
        #else
        GB_cuda_vssp_copy_Cp <<<grid, block1, 0, stream>>> (C, A) ;
        CUDA_OK (cudaGetLastError ()) ;
        #endif

        // the single search-or-zombie pass
        GB_cuda_ewise_vssp_zphase <<<grid, block5, 0, stream>>>
            (C, anz, A, B, A_slice_kfirst, theta, zcount) ;
        CUDA_OK (cudaGetLastError ()) ;

        uint64_t nz = 0 ;
        CUDA_OK (cudaMemcpyAsync (&nz, zcount, sizeof (uint64_t),
            cudaMemcpyDeviceToHost, stream)) ;
        CUDA_OK (cudaStreamSynchronize (stream)) ;   // the one sync

        C->nvals = anz ;            // GB_nnz = Cp[nvec] = anz ; live = anz - nz
        C->nzombies = nz ;
        C->jumbled = false ;
        // no misses -> C keeps A's non-empty columns (no recompute at wait);
        // with zombies, the select rebuilds the structure (and nvec_nonempty).
        C->nvec_nonempty = (nz == 0) ? A->nvec_nonempty : -1 ;
        C->magic = GB_MAGIC ;
        GB_FREE_WORKSPACE ;
        return (GrB_SUCCESS) ;
    }
    #else

    //--------------------------------------------------------------------------
    // phase 3 scratch: task offsets + the scan scalar
    //--------------------------------------------------------------------------

    // GPU-only scratch + the scan scalar: stream-ordered device memory
    CUDA_OK (cudaMallocAsync ((void **) &Task_Cstart,
        (ntasks + 1) * sizeof (int64_t), stream)) ;
    CUDA_OK (cudaMallocAsync ((void **) &d_total, sizeof (int64_t), stream)) ;

    //--------------------------------------------------------------------------
    // phase 3: compute the size of C for each task  (|C_t|)
    //--------------------------------------------------------------------------

    // KERNEL LAUNCH 2: phase3.  No barrier: phase4 scan is stream-ordered.
    GB_cuda_ewise_vssp_phase3 <<<grid, block3, 0, stream>>>
        (Task_Cstart, ntasks, anz, A, B, A_slice_kfirst) ;
    CUDA_OK (cudaGetLastError ()) ;

    //--------------------------------------------------------------------------
    // phase 4 (GPU): exclusive cumsum of |C_t| on-device; cnz comes back
    //--------------------------------------------------------------------------

    GB_cuda_ewise_vssp_escan<int64_t> <<<1, 1, 0, stream>>>
        (Task_Cstart, ntasks, d_total) ;
    CUDA_OK (cudaGetLastError ()) ;
    int64_t cnz = 0 ;
    CUDA_OK (cudaMemcpyAsync (&cnz, d_total, sizeof (int64_t),
        cudaMemcpyDeviceToHost, stream)) ;
    CUDA_OK (cudaStreamSynchronize (stream)) ;   // need cnz to size C

    // allocate C->[bix]  (output: managed memory; the host reads it)
    GB_OK (GB_bix_alloc (C, cnz, (C->vdim == 1) ? GxB_SPARSE : GxB_HYPERSPARSE,
        /* bitmap_calloc: */ false, /* numeric: */ true, GB_C_ISO)) ;
    C->nvals = cnz ;
    C->jumbled = false ;

    //--------------------------------------------------------------------------
    // phase 5: compute the pattern and values of C in coordinate form
    //--------------------------------------------------------------------------

    // Cj workspace (device, GPU-only), with the Cj [-1] sentinel value
    CUDA_OK (cudaMallocAsync (&W_0, (cnz + 1) * sizeof (GB_Cj_TYPE), stream)) ;
    GB_Cj_TYPE *Cj = ((GB_Cj_TYPE *) W_0) + 1 ;

    // KERNEL LAUNCH 3: phase5.  No barrier: phase6 is stream-ordered.
    GB_cuda_ewise_vssp_phase5 <<<grid, block5, 0, stream>>>
        (C, Cj, Task_Cstart, ntasks, anz, A, B, A_slice_kfirst, theta) ;
    CUDA_OK (cudaGetLastError ()) ;

    //--------------------------------------------------------------------------
    // phase 6: find leading entries of each column of C
    //--------------------------------------------------------------------------

    uint16_t *JDelta = NULL ;
    GB_Cp_TYPE *JDeltaSum = NULL ;
    int64_t nchunks_in_C = GB_ICEIL (cnz, CHUNKSIZE6) ;
    int64_t cnvec = 0 ;

    if (C->vdim == 1)
    {
        cnvec = 1 ;
    }
    else
    {
        // device, GPU-only workspace for phases 6 and 7
        CUDA_OK (cudaMallocAsync (&W_6,
            (cnz + 1 + CHUNKSIZE6) * sizeof (uint16_t), stream)) ;
        CUDA_OK (cudaMallocAsync (&W_7,
            (nchunks_in_C + 2) * sizeof (GB_Cp_TYPE), stream)) ;
        JDelta    = ((uint16_t   *) W_6) + 1 ;
        JDeltaSum = ((GB_Cp_TYPE *) W_7) + 1 ;

        // KERNEL LAUNCH 4: phase6.  No barrier.
        GB_cuda_ewise_vssp_phase6 <<<grid, block6, 0, stream>>>
            (JDelta, JDeltaSum, Cj, cnz, nchunks_in_C) ;
        CUDA_OK (cudaGetLastError ()) ;

        // phase 7 prologue (GPU): exclusive cumsum of JDeltaSum on the device;
        // only cnvec comes back, to size C->p and C->h
        GB_cuda_ewise_vssp_escan<GB_Cp_TYPE> <<<1, 1, 0, stream>>>
            (JDeltaSum, nchunks_in_C, d_total) ;
        CUDA_OK (cudaGetLastError ()) ;
        CUDA_OK (cudaMemcpyAsync (&cnvec, d_total, sizeof (int64_t),
            cudaMemcpyDeviceToHost, stream)) ;
        CUDA_OK (cudaStreamSynchronize (stream)) ;   // need cnvec to size Cp/Ch
    }

    //--------------------------------------------------------------------------
    // phase 7: construct Cp and Ch  (skipped if C is a vector)
    //--------------------------------------------------------------------------

    // allocate C->p and C->h  (output: managed memory; the host reads them)
    C->p_mem = mem ;
    C->p = GB_MALLOC_MEMORY (cnvec+1, sizeof (GB_Cp_TYPE), &(C->p_mem)) ;
    if (C->vdim == 1)
    {
        C->h = NULL ;
        C->plen = 1 ;
    }
    else
    {
        C->h_mem = mem ;
        C->h = GB_MALLOC_MEMORY (cnvec, sizeof (GB_Cj_TYPE), &(C->h_mem)) ;
        C->plen = cnvec ;
    }
    if (C->p == NULL || (C->h == NULL && C->vdim != 1))
    {
        GB_FREE_ALL ;
        return (GrB_OUT_OF_MEMORY) ;
    }

    C->nvec = cnvec ;
    C->nvec_nonempty = cnvec ;

    if (C->vdim == 1)
    {
        GB_Cp_TYPE *Cp = (GB_Cp_TYPE *) C->p ;
        Cp [0] = 0 ;
        Cp [1] = cnz ;
    }
    else
    {
        // KERNEL LAUNCH 5: phase7.  No barrier here (see final sync below).
        GB_cuda_ewise_vssp_phase7 <<<grid, block6, 0, stream>>>
            (C, JDelta, JDeltaSum, Cj, cnz, nchunks_in_C) ;
        CUDA_OK (cudaGetLastError ()) ;
    }

    //--------------------------------------------------------------------------
    // one final barrier: C is complete on the device when this method returns
    //--------------------------------------------------------------------------

    CUDA_OK (cudaStreamSynchronize (stream)) ;

    C->magic = GB_MAGIC ;
    GB_FREE_WORKSPACE ;
    return (GrB_SUCCESS) ;
    #endif
}
