//------------------------------------------------------------------------------
// GB_mex_test61: bitmap C=A*D performance
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Performance: C = A*D with A bitmap and D diagonal runs on one thread
// in GraphBLAS v10.5.3 and earlier.
//
// GB_AxB_meta does not use colscale when A is bitmap ("todo: A*D colscale
// with A bitmap"), so C = A*D goes to GB_AxB_saxpy, which computes a bitmap C
// with GB_AxB_dot2 (A not transposed).  dot2 estimates its work as nnz(B)
// when A is bitmap or full and B is sparse ("only B is scanned"), but each
// entry B(k,j) is applied to all of A(:,k), so the work is about
// cvlen * nnz(B).  A diagonal D has n entries, below the 64K chunk for n <
// 65536, so the product runs on a single thread whatever its size.
//
// The same product with A held sparse uses colscale and all the threads.
// python-graphblas meets this as D @ A on matrices held by row (A' * D' in
// SuiteSparse's by-column view), when it scales the rows of a dense-ish
// matrix: agg.argmin and agg.argmax rowwise.
//
// Case (FP64, every matrix held by column, PLUS_TIMES, a factory semiring):
//   A: m x n with about 63% of its entries present (1e7 random tuples, so A is
//   bitmap by default), m = 5000, n = 2000.  D: n x n diagonal, all present.
//   bitmap: C = A*D, A bitmap (the default sparsity)
//   sparse: C = A*D, A held sparse (GxB_SPARSITY_CONTROL = GxB_SPARSE)
// Each time is the best of 5, at 1 thread and at all threads.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL ;

static bool burble = false ;

#define NREPS 5

static uint64_t state = 42 ;

//------------------------------------------------------------------------------
// next: get next random value
//------------------------------------------------------------------------------

static uint64_t next (void)     // splitmix64
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL) ;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL ;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL ;
    return z ^ (z >> 31) ;
}

//------------------------------------------------------------------------------
// now: return the current time
//------------------------------------------------------------------------------

static double now (void)
{
    return (GB_omp_get_wtime ( )) ;
}

//------------------------------------------------------------------------------
// run: test C=A*D and return the run time
//------------------------------------------------------------------------------

static double run (GrB_Matrix C, GrB_Matrix A, GrB_Matrix D)
{
    GrB_Info info ;
    double t0 = now ( ) ;
    OK (GrB_mxm (C, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, D, NULL)) ;
    OK (GrB_wait (C, GrB_MATERIALIZE)) ;
    return (now ( ) - t0) ;
}

//------------------------------------------------------------------------------
// best: run the test and return the best time
//------------------------------------------------------------------------------

static double best (GrB_Matrix C, GrB_Matrix A, GrB_Matrix D)
{
    double t = INFINITY ;
    for (int r = 0 ; r < NREPS ; r++) t = fmin (t, run (C, A, D)) ;
    return (t) ;
}

//------------------------------------------------------------------------------
// GB_mex_test61 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                        \
{                                                       \
    if (Ri != NULL) { mxFree (Ri) ; } ; Ri = NULL ;     \
    if (Ci != NULL) { mxFree (Ci) ; } ; Ci = NULL ;     \
    if (X  != NULL) { mxFree (X ) ; } ; X  = NULL ;     \
    GrB_Matrix_free (&A) ;                              \
    GrB_Matrix_free (&Asparse) ;                        \
    GrB_Matrix_free (&D) ;                              \
    GrB_Matrix_free (&C1) ;                             \
    GrB_Matrix_free (&C2) ;                             \
    GrB_Matrix_free (&E) ;                              \
    GrB_Vector_free (&d) ;                              \
}

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{

    //--------------------------------------------------------------------------
    // startup GraphBLAS
    //--------------------------------------------------------------------------

    GrB_Info info ;
    bool malloc_debug = GB_mx_get_global (true) ;
    GrB_Index *Ri = NULL, *Ci = NULL ;
    double *X = NULL ;
    GrB_Matrix A = NULL, Asparse = NULL, D = NULL, C1 = NULL, C2 = NULL,
        E = NULL ;
    GrB_Vector d = NULL ;

    int ctrl, burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, true, GxB_BURBLE)) ;

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_BY_COL, GxB_FORMAT)) ;
    int nmax ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &nmax, GxB_NTHREADS)) ;
    int version [3] ;
    OK (GxB_Global_Option_get_INT32 (GxB_LIBRARY_VERSION, version)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d, %d threads available\n",
        version [0], version [1], version [2], nmax) ;

    //--------------------------------------------------------------------------
    // construct random test matrix and vector
    //--------------------------------------------------------------------------

    // A: m x n, 1e7 random tuples (duplicates merged), bitmap by default
    GrB_Index m = 5000, n = 2000, ntuples = 10000000 ;
    Ri = mxMalloc (ntuples * sizeof (GrB_Index)) ;
    Ci = mxMalloc (ntuples * sizeof (GrB_Index)) ;
    X  = mxMalloc (ntuples * sizeof (double)) ;

    for (GrB_Index p = 0 ; p < ntuples ; p++)
    {
        Ri [p] = next ( ) % m ;
        Ci [p] = next ( ) % n ;
        X [p] = (double) (next ( ) % 100) ;
    }

    OK (GrB_Matrix_new (&A, GrB_FP64, m, n)) ;
    OK (GrB_Matrix_build_FP64 (A, Ri, Ci, X, ntuples, GrB_FIRST_FP64)) ;
    OK (GrB_wait (A, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_dup (&Asparse, A)) ;
    OK (GrB_Matrix_set_INT32 (Asparse, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_wait (Asparse, GrB_MATERIALIZE)) ;
    mxFree (Ri) ;
    mxFree (Ci) ;
    mxFree (X) ;
    Ri = NULL ;
    Ci = NULL ;
    X = NULL ;

    // D: n x n diagonal with every entry present
    OK (GrB_Vector_new (&d, GrB_FP64, n)) ;
    for (GrB_Index k = 0 ; k < n ; k++)
    {
        OK (GrB_Vector_setElement_FP64 (d, 1.0 + (double) (k % 7), k)) ;
    }
    OK (GrB_Matrix_diag (&D, d, 0)) ;
    OK (GrB_wait (D, GrB_MATERIALIZE)) ;

    GrB_Index anz ;
    int32_t s1, s2 ;
    OK (GrB_Matrix_nvals (&anz, A)) ;
    OK (GrB_Matrix_get_INT32 (A, &s1, GxB_SPARSITY_STATUS)) ;
    OK (GrB_Matrix_get_INT32 (Asparse, &s2, GxB_SPARSITY_STATUS)) ;
    printf ("A: %lu x %lu, %lu entries; sparsity %d (bitmap is %d) and %d"
        " (sparse is %d); D: %lu x %lu diagonal\n", (unsigned long) m,
        (unsigned long) n, (unsigned long) anz, s1, GxB_BITMAP, s2,
        GxB_SPARSE, (unsigned long) n, (unsigned long) n) ;

    //--------------------------------------------------------------------------
    // run with burble, if requested
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&C1, GrB_FP64, m, n)) ;
    OK (GrB_Matrix_new (&C2, GrB_FP64, m, n)) ;
    if (burble)
    {
        OK (GrB_Global_set_INT32 (GrB_GLOBAL, true, GxB_BURBLE)) ;
        printf ("bitmap:\n") ;
        run (C1, A, D) ;
        printf ("sparse:\n") ;
        run (C2, Asparse, D) ;
        OK (GrB_Global_set_INT32 (GrB_GLOBAL, false, GxB_BURBLE)) ;
    }

    //--------------------------------------------------------------------------
    // run without burble, and print the run times
    //--------------------------------------------------------------------------

    printf ("%-8s %12s %12s %8s\n", "threads", "bitmap", "sparse", "ratio") ;
    double ratio = 0 ;
    int threads [2] = { 1, nmax } ;
    for (int ti = 0 ; ti < 2 ; ti++)
    {
        OK (GrB_Global_set_INT32 (GrB_GLOBAL, threads [ti], GxB_NTHREADS)) ;
        double t1 = best (C1, A, D) ;
        double t2 = best (C2, Asparse, D) ;
        ratio = t1 / t2 ;
        printf ("%-8d %9.2f ms %9.2f ms %7.1fx\n", threads [ti], 1e3 * t1,
            1e3 * t2, ratio) ;
    }
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, nmax, GxB_NTHREADS)) ;

    //--------------------------------------------------------------------------
    // the two results must be the same
    //--------------------------------------------------------------------------

    bool same = false ;
    GrB_Index n1, n2, n3 ;
    OK (GrB_Matrix_nvals (&n1, C1)) ;
    OK (GrB_Matrix_nvals (&n2, C2)) ;
    OK (GrB_Matrix_new (&E, GrB_BOOL, m, n)) ;
    OK (GrB_Matrix_eWiseMult_BinaryOp (E, NULL, NULL, GrB_EQ_FP64, C1, C2,
        NULL)) ;
    OK (GrB_Matrix_select_BOOL (E, NULL, NULL, GrB_VALUEEQ_BOOL, E, true,
        NULL)) ;
    OK (GrB_Matrix_nvals (&n3, E)) ;
    same = (n1 == n2 && n2 == n3) ;
    printf ("results %s (%lu entries)\n", same ? "agree" : "DIFFER",
        (unsigned long) n1) ;
    CHECK (same) ;

    //--------------------------------------------------------------------------
    // ensure the run times are sane
    //--------------------------------------------------------------------------

    printf ("ratio of bitmap / sparse time, with %d threads: %g\n",
        nmax, ratio) ;
    if (nmax >= 4)
    {
        // the bitmap time should be faster than the sparse time with 8 or more
        // threads (ratio < 1).  With the performance bug in 10.5.3, the ratio
        // could be 15 or more with 32 threads, indicating that the bitmap time
        // is much slower than expected.
        CHECK (ratio < 4) ;
    }

    //--------------------------------------------------------------------------
    // free workspace and finalize GraphBLAS
    //--------------------------------------------------------------------------

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

