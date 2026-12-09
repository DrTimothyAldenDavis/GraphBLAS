//------------------------------------------------------------------------------
// GB_mex_test67: masked saxpy performance
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier, C<M> = A*B with a very sparse mask M and
// full A and B held by row runs a masked saxpy that does all of A*B's work.
// GB_AxB_meta's auto selection for C<M>=A*B (no transposes, after the by-row
// operands are seen as their by-column transposes) is saxpy unless A is
// hypersparse and B bitmap/full; the mask is not considered.  The masked saxpy
// still forms every product A(i,k)*B(k,j) (axbwork m*k*n) and keeps the few
// the mask allows.  For C<M>=A'*B, GB_AxB_dot3_control picks the masked dot
// product (dot3) whenever M is sparse and not complemented, which costs about
// nnz(M)*k.  GxB_AxB_DOT on C<M>=A*B transposes B and runs dot3: the same
// answer, hundreds of times faster here.  This is an SDDMM (sampled
// dense-dense matrix multiply), the core of graph attention and of factor
// models evaluated at the observed entries.
//
// In v10.6.0 and later, the algorithmic selection has changed, and now the
// default selection uses the dot method instead.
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
//   trans+dot:      Bt = B' (GrB_transpose), then C<M> = A*Bt' with
//                   GrB_DESC_RST1, both counted
//   saxpy:          C<M> = A*B, GxB_AxB_SAXPY method (this will be slow)
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#define NREPS 5
static const char *name [4] = { "default", "dot", "trans+dot", "saxpy" } ;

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
// get_matrix: a nrows x ncols FP64 matrix held by row, values in [0.5, 1.5)
//------------------------------------------------------------------------------

// The matrix is returned as full, or as bitmap with 50% entries present.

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

static GrB_Matrix get_matrix (GrB_Index nrows, GrB_Index ncols, bool bitmap)
{
    GrB_Info info ;
    GrB_Matrix A = NULL ;
    GrB_Index *Ir = NULL, *Jc = NULL ;
    double *X = NULL ;

    GrB_Index nz = nrows * ncols ;
    Ir = mxMalloc (nz * sizeof (GrB_Index)) ;
    Jc = mxMalloc (nz * sizeof (GrB_Index)) ;
    X  = mxMalloc (nz * sizeof (double)) ;

    GrB_Index anz = 0 ;
    for (GrB_Index p = 0 ; p < nz ; p++)
    {
        if (bitmap && (next ( ) % 2) == 1) continue ;
        Ir [anz] = p / ncols ;
        Jc [anz] = p % ncols ;
        X  [anz] = 0.5 + (next ( ) >> 11) * 0x1.0p-53 ;
        anz++ ;
    }
    OK (GrB_Matrix_new (&A, GrB_FP64, nrows, ncols)) ;
    OK (GrB_Matrix_build_FP64 (A, Ir, Jc, X, anz, GrB_PLUS_FP64)) ;
    OK (GrB_Matrix_set_INT32 (A, bitmap ? GxB_BITMAP : GxB_FULL,
        GxB_SPARSITY_CONTROL)) ;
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

    if (method == 0)
    {
        // default
        OK (GrB_mxm (C, M, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, B, d)) ;
    }
    else if (method == 1)
    {
        // dot
        OK (GrB_Descriptor_set_INT32 (d, GxB_AxB_DOT, GxB_AxB_METHOD)) ;
        OK (GrB_mxm (C, M, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, B, d)) ;
    }
    else if (method == 2)
    {
        // trans+dot: Bt = B', then C<M> = A*Bt' (dot3 on A and Bt by row)
        GrB_Index k, n ;
        OK (GrB_Matrix_nrows (&k, B)) ;
        OK (GrB_Matrix_ncols (&n, B)) ;
        OK (GrB_Matrix_new (&Bt, GrB_FP64, n, k)) ;
        OK (GrB_transpose (Bt, NULL, NULL, B, NULL)) ;
        OK (GrB_Descriptor_set_INT32 (d, GrB_TRAN, GrB_INP1)) ;
        OK (GrB_mxm (C, M, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, Bt, d)) ;
    }
    else if (method == 3)
    {
        // saxpy: this will be slow
        OK (GrB_Descriptor_set_INT32 (d, GxB_AxB_SAXPY, GxB_AxB_METHOD)) ;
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
#define FREE_ALL                            \
{                                           \
    for (int i = 0 ; i < 4 ; i++)           \
    {                                       \
        GrB_Matrix_free (&C [i]) ;          \
    }                                       \
    GrB_Matrix_free (&A) ;                  \
    GrB_Matrix_free (&B) ;                  \
    GrB_Matrix_free (&M) ;                  \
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
    bool burble = false ;
    GrB_Matrix A = NULL, B = NULL, M = NULL,
        C [4] = { NULL, NULL, NULL, NULL } ;

    int ctrl, burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;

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

    #define NCASES 5
    struct
    {
        GrB_Index n, k, nzm ;
        bool a_bitmap, b_bitmap ;
    }
    cases [NCASES] =
    {
        //   n   k    nzm  a_bitmap b_bitmap
        { 4000, 32, 40000, false,   false },
        { 1899, 32, 20000, false,   false },
        { 1899, 32, 20000, true ,   false },
        { 1899, 32, 20000, false,   true  },
        { 1899, 32, 20000, true ,   true  }
    } ;
    #define NTHREAD_CASES 4
    int threads [NTHREAD_CASES] = { 1, 4, 8, 16 } ;
    bool performance_ok = true ;
    bool accuracy_ok = true ;

    for (int c = 0 ; c < NCASES ; c++)
    {

        //----------------------------------------------------------------------
        // create the test problem
        //----------------------------------------------------------------------

        GrB_Index n = cases [c].n, k = cases [c].k ;
        printf ("\n=================== C<M,struct,replace> = A*B, A %s, B %s\n",
            cases [c].a_bitmap ? "bitmap" : "full",
            cases [c].b_bitmap ? "bitmap" : "full") ;

        A = get_matrix (n, k, cases [c].a_bitmap) ;
        B = get_matrix (k, n, cases [c].b_bitmap) ;
        M = mask (n, cases [c].nzm) ;
        GrB_Index nzm ;
        OK (GrB_Matrix_nvals (&nzm, M)) ;
        for (int i = 0 ; i < 4 ; i++)
        {
            OK (GrB_Matrix_new (&C [i], GrB_FP64, n, n)) ;
        }

        printf ("n = %lu, k = %lu, nnz(M) = %lu\n",
            (unsigned long) n, (unsigned long) k, (unsigned long) nzm) ;

        //----------------------------------------------------------------------
        // run with burble enabled
        //----------------------------------------------------------------------

        if (burble)
        {
            OK (GrB_Global_set_INT32 (GrB_GLOBAL, true, GxB_BURBLE)) ;
            for (int i = 0 ; i < 4 ; i++)
            {
                printf ("%s:\n", name [i]) ;
                run (C [i], M, A, B, i) ;
            }
            OK (GrB_Global_set_INT32 (GrB_GLOBAL, false, GxB_BURBLE)) ;
        }
        printf ("threads  %-12s %-12s %-12s %-12s    ratio\n",
            name [0], name [1], name [2], name [3]) ;

        //----------------------------------------------------------------------
        // run for performance
        //----------------------------------------------------------------------

        for (int ti = 0 ; ti < NTHREAD_CASES ; ti++)
        {
            int nth = (threads [ti] < nmax) ? threads [ti] : nmax ;
            OK (GrB_Global_set_INT32 (GrB_GLOBAL, nth, GxB_NTHREADS)) ;
            double t [4] ;
            for (int i = 0 ; i < 4 ; i++)
            {
                t [i] = INFINITY ;
                for (int r = 0 ; r < NREPS ; r++)
                {
                    t [i] = fmin (t [i], run (C [i], M, A, B, i)) ;
                }
            }
            double ratio = t [0] / fmin (t [1], t [2]) ;
            printf ("%4d %9.3f ms %9.3f ms %9.3f ms %12.3f ms %12.3fx\n", nth,
                1e3 * t [0], 1e3 * t [1], 1e3 * t [2], 1e3 * t [3], ratio) ;
            if (ratio > 10) performance_ok = false ;
            if (threads [ti] > nmax) break ;
        }

        //----------------------------------------------------------------------
        // check the result
        //----------------------------------------------------------------------

        OK (GrB_Global_set_INT32 (GrB_GLOBAL, nmax, GxB_NTHREADS)) ;
        double d1 = diff (C [0], C [1]) ;
        double d2 = diff (C [0], C [2]) ;
        double d3 = diff (C [0], C [3]) ;
        printf ("max |%s - %-10s| = %g\n", d1, name [0], name [1]) ;
        printf ("max |%s - %-10s| = %g\n", d2, name [0], name [2]) ;
        printf ("max |%s - %-10s| = %g\n", d3, name [0], name [3]) ;
        if (!(d1 <= 1e-12*k && d2 <= 1e-12*k && d3 <= 1e-12*k))
        {
            accuracy_ok = false ;
        }

        FREE_ALL ;
    }

    printf ("Performance: %s\n", performance_ok ? "OK" : "bad, tests fail") ;
    printf ("Accuraccy:   %s\n", accuracy_ok    ? "OK" : "bad, tests fail") ;
    CHECK (performance_ok) ;
    CHECK (accuracy_ok) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

