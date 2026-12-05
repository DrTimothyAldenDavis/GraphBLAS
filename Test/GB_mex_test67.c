//------------------------------------------------------------------------------
// GB_mex_test67: masked saxpy performance
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Performance: C<M> = A*B with a very sparse mask M and full A and B held by
// row runs a masked saxpy that does all of A*B's work.
//
// In GraphBLAS v10.5.3 and earlier, GB_AxB_meta's auto selection for C<M>=A*B
// (no transposes, after the by-row operands are seen as their by-column
// transposes) is saxpy unless A is hypersparse and B bitmap/full; the mask is
// not considered.  The masked saxpy still forms every product A(i,k)*B(k,j)
// (axbwork m*k*n) and keeps the few the mask allows.  For C<M>=A'*B,
// GB_AxB_dot3_control picks the masked dot product (dot3) whenever M is sparse
// and not complemented, which costs about nnz(M)*k.  GxB_AxB_DOT on C<M>=A*B
// transposes B and runs dot3: the same answer, hundreds of times faster here.
// This is an SDDMM (sampled dense-dense matrix multiply), the core of graph
// attention and of factor models evaluated at the observed entries.
//
// In v10.6.0 and later, the algorithmic selection has changed.
//
// Cases (FP64, every matrix held by row):
//   A: n x k full, B: k x n full, M: n x n with nnz(M) random entries (BOOL,
//   used as a structural mask, with replace).  C<M,struct> = A*B (PLUS_TIMES).
//   n = 4000, k = 32, nnz(M) = 4e4 (and n = 1899, k = 32, nnz(M) = 2e4, the
//   SNAP CollegeMsg size where a python-graphblas user met it).
//
// Each time is the best of 5, at 1 and 8 threads:
//   default:        C<M> = A*B, GxB_DEFAULT method
//   dot:            C<M> = A*B, GxB_AxB_DOT (SuiteSparse transposes B)
//   transpose+dot3: Bt = B' (GrB_transpose), then C<M> = A*Bt' with
//                   GrB_DESC_RST1, both counted
//
// status: 0 if the default is never more than 10x slower than the
// faster of the other two; 1 if it is (the slow choice reproduces); 2 a
// GraphBLAS call failed; 3 the methods disagree on the result.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#define NREPS 5
static const char *names [3] = { "default", "dot", "transpose+dot3" } ;

//------------------------------------------------------------------------------
// random number generator
//------------------------------------------------------------------------------

static uint64_t state = 42 ;
static uint64_t next (void)     // splitmix64
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL) ;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL ;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL ;
    return (z ^ (z >> 31)) ;
}

//------------------------------------------------------------------------------
// full: a full nrows x ncols FP64 matrix held by row, values in [0.5, 1.5)
//------------------------------------------------------------------------------

#undef  FREE_WORKSPACE
#define FREE_WORKSPACE                              \
{                                                   \
    if (Ir != NULL) { mxFree (Ir) ; } Ir = NULL ;   \
    if (Jc != NULL) { mxFree (Jc) ; } Jc = NULL ;   \
    if (X  != NULL) { mxFree (X ) ; } X  = NULL ;   \
}

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    FREE_WORKSPACE ;                                \
    GrB_Matrix_free (&A) ;                          \
}

static GrB_Matrix full (GrB_Index nrows, GrB_Index ncols)
{
    GrB_Info info ;
    GrB_Matrix A = NULL ;
    GrB_Index *Ir = NULL, *Jc = NULL ;
    double *X = NULL ;

    GrB_Index nz = nrows * ncols ;
    Ir = mxMalloc (nz * sizeof (GrB_Index)) ;
    Jc = mxMalloc (nz * sizeof (GrB_Index)) ;
    X  = mxMalloc (nz * sizeof (double)) ;

    for (GrB_Index p = 0 ; p < nz ; p++)
    {
        Ir [p] = p / ncols ;
        Jc [p] = p % ncols ;
        X  [p] = 0.5 + (next ( ) >> 11) * 0x1.0p-53 ;
    }
    OK (GrB_Matrix_new (&A, GrB_FP64, nrows, ncols)) ;
    OK (GrB_Matrix_build_FP64 (A, Ir, Jc, X, nz, GrB_PLUS_FP64)) ;
    OK (GrB_wait (A, GrB_MATERIALIZE)) ;

    FREE_WORKSPACE ;
    return (A) ;
}

//------------------------------------------------------------------------------
// mask: an n x n BOOL mask with nz random entries (duplicates merged)
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    FREE_WORKSPACE ;                                \
    GrB_Matrix_free (&M) ;                          \
}

static GrB_Matrix mask (GrB_Index n, GrB_Index nz)
{
    GrB_Info info ;
    GrB_Matrix M = NULL ;
    GrB_Index *Ir = NULL, *Jc = NULL ;
    bool *X = NULL ;

    Ir = mxMalloc (nz * sizeof (GrB_Index)) ;
    Jc = mxMalloc (nz * sizeof (GrB_Index)) ;
    X  = mxMalloc (nz * sizeof (bool)) ;

    for (GrB_Index p = 0 ; p < nz ; p++)
    {
        Ir [p] = next ( ) % n ;
        Jc [p] = next ( ) % n ;
        X  [p] = true ;
    }

    OK (GrB_Matrix_new (&M, GrB_BOOL, n, n)) ;
    OK (GrB_Matrix_build_BOOL (M, Ir, Jc, X, nz, GrB_LOR)) ;
    OK (GrB_wait (M, GrB_MATERIALIZE)) ;

    FREE_WORKSPACE ;
    return (M) ;
}

//------------------------------------------------------------------------------
// run: C<M,struct,replace> = A*B by one method; returns the time
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Descriptor_free (&d) ;          \
    GrB_Matrix_free (&Bt) ;             \
}

static double run (GrB_Matrix C, GrB_Matrix M, GrB_Matrix A, GrB_Matrix B,
    int method)
{
    GrB_Info info ;
    GrB_Descriptor d = NULL ;
    GrB_Matrix Bt = NULL ;

    OK (GrB_Descriptor_new (&d)) ;
    OK (GrB_Descriptor_set_INT32 (d, GrB_REPLACE, GrB_OUTP)) ;
    OK (GrB_Descriptor_set_INT32 (d, GrB_STRUCTURE, GrB_MASK)) ;
    double t0 = GB_omp_get_wtime ( ) ;

    if (method == 2)
    {
        // transpose+dot3: Bt = B', then C<M> = A*Bt' (dot3 on A and Bt by row)
        GrB_Index k, n ;
        OK (GrB_Matrix_nrows (&k, B)) ;
        OK (GrB_Matrix_ncols (&n, B)) ;
        OK (GrB_Matrix_new (&Bt, GrB_FP64, n, k)) ;
        OK (GrB_transpose (Bt, NULL, NULL, B, NULL)) ;
        OK (GrB_Descriptor_set_INT32 (d, GrB_TRAN, GrB_INP1)) ;
        OK (GrB_mxm (C, M, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, Bt, d)) ;
    }
    else
    {
        if (method == 1)
        {
            OK (GrB_Descriptor_set_INT32 (d, GxB_AxB_DOT, GxB_AxB_METHOD)) ;
        }
        OK (GrB_mxm (C, M, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, B, d)) ;
    }
    OK (GrB_wait (C, GrB_MATERIALIZE)) ;
    double t = GB_omp_get_wtime ( ) - t0 ;

    FREE_ALL ;
    return (t) ;
}

//------------------------------------------------------------------------------
// diff: max |C1 - C2| over the union of entries, or Inf if the patterns differ
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&D) ;              \
}

static double diff (GrB_Matrix C1, GrB_Matrix C2)
{
    GrB_Info info ;
    GrB_Matrix D = NULL ;
    GrB_Index n1, n2, nrows, ncols ;

    OK (GrB_Matrix_nvals (&n1, C1)) ;
    OK (GrB_Matrix_nvals (&n2, C2)) ;
    if (n1 != n2) return (INFINITY) ;
    OK (GrB_Matrix_nrows (&nrows, C1)) ;
    OK (GrB_Matrix_ncols (&ncols, C1)) ;
    OK (GrB_Matrix_new (&D, GrB_FP64, nrows, ncols)) ;
    OK (GrB_Matrix_eWiseAdd_BinaryOp (D, NULL, NULL, GrB_MINUS_FP64, C1, C2,
        NULL)) ;
    OK (GrB_Matrix_apply (D, NULL, NULL, GrB_ABS_FP64, D, NULL)) ;
    double d = 0 ;
    OK (GrB_Matrix_reduce_FP64 (&d, NULL, GrB_MAX_MONOID_FP64, D, NULL)) ;
    GrB_Index nd ;
    OK (GrB_Matrix_nvals (&nd, D)) ;
    FREE_ALL ;
    return ((nd == n1) ? d : INFINITY) ;
}

//------------------------------------------------------------------------------
// GB_mex_test67 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    for (int m = 0 ; m < 3 ; m++)       \
    {                                   \
        GrB_Matrix_free (&C [m]) ;      \
    }                                   \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&B) ;              \
    GrB_Matrix_free (&M) ;              \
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
    bool burble = true ;
    GrB_Matrix A = NULL, B = NULL, M = NULL, C [3] = { NULL, NULL, NULL } ;

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, GxB_BY_ROW, GxB_FORMAT)) ;
    int nmax ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &nmax, GxB_NTHREADS)) ;
    int version [3] ;
    OK (GxB_Global_Option_get_INT32 (GxB_LIBRARY_VERSION, version)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d, %d threads available\n",
        version [0], version [1], version [2], nmax) ;

    //--------------------------------------------------------------------------
    // test each case
    //--------------------------------------------------------------------------

    struct { GrB_Index n, k, nzm ; } cases [2] =
        { { 4000, 32, 40000 }, { 1899, 32, 20000 } } ;
    int threads [2] = { 1, 8 } ;
    int status = 0 ;

    for (int c = 0 ; c < 2 ; c++)
    {

        //----------------------------------------------------------------------
        // create the test problem
        //----------------------------------------------------------------------

        GrB_Index n = cases [c].n, k = cases [c].k ;
        A = full (n, k) ;
        B = full (k, n) ;
        M = mask (n, cases [c].nzm) ;
        GrB_Index nzm ;
        OK (GrB_Matrix_nvals (&nzm, M)) ;
        GrB_Matrix C [3] ;
        for (int m = 0 ; m < 3 ; m++)
        {
            OK (GrB_Matrix_new (&C [m], GrB_FP64, n, n)) ;
        }
        printf ("\nn = %lu, k = %lu, nnz(M) = %lu (A*B has %.1e products)\n",
            (unsigned long) n, (unsigned long) k, (unsigned long) nzm,
            (double) n * n * k) ;

        //----------------------------------------------------------------------
        // run with burble enabled
        //----------------------------------------------------------------------

        if (burble)
        {
            OK (GrB_Global_set_INT32 (GrB_GLOBAL, true, GxB_BURBLE)) ;
            for (int m = 0 ; m < 3 ; m++)
            {
                printf ("%s:\n", names [m]) ;
                run (C [m], M, A, B, m) ;
            }
            OK (GrB_Global_set_INT32 (GrB_GLOBAL, false, GxB_BURBLE)) ;
        }
        printf ("%-8s %12s %12s %16s %10s\n", "threads", "default", "dot",
            "transpose+dot3", "ratio") ;

        //----------------------------------------------------------------------
        // run for performance
        //----------------------------------------------------------------------

        for (int ti = 0 ; ti < 2 ; ti++)
        {
            int nth = threads [ti] < nmax ? threads [ti] : nmax ;
            OK (GrB_Global_set_INT32 (GrB_GLOBAL, nth, GxB_NTHREADS)) ;
            double t [3] ;
            for (int m = 0 ; m < 3 ; m++)
            {
                t [m] = INFINITY ;
                for (int r = 0 ; r < NREPS ; r++)
                {
                    t [m] = fmin (t [m], run (C [m], M, A, B, m)) ;
                }
            }
            double ratio = t [0] / fmin (t [1], t [2]) ;
            printf ("%-8d %9.3f ms %9.3f ms %13.3f ms %9.0fx\n", nth,
                1e3 * t [0], 1e3 * t [1], 1e3 * t [2], ratio) ;
            if (ratio > 10) status = (status == 0) ? 1 : status ;
        }

        //----------------------------------------------------------------------
        // check the result
        //----------------------------------------------------------------------

        OK (GrB_Global_set_INT32 (GrB_GLOBAL, nmax, GxB_NTHREADS)) ;
        double d1, d2 ;
        d1 = diff (C [0], C [1]) ;
        d2 = diff (C [0], C [2]) ;
        printf ("max |default - dot| = %g, max |default - transpose+dot3| = "
            "%g\n", d1, d2) ;
        if (!(d1 <= 1e-12 * k && d2 <= 1e-12 * k)) status = 3 ;

        FREE_ALL ;
    }

    printf ("\n%s\n", status == 0 ? "default within 10x of the dot product: OK"
        : status == 1 ? "default more than 10x slower than the dot product: "
          "the slow choice reproduces" : "the methods disagree") ;
    CHECK (status == 0) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

