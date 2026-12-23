//------------------------------------------------------------------------------
// GB_mex_test77: test C<M>+A with fine tasks and dense vectors in M
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// With 2 or more threads, a vector of M can be split between several fine
// tasks.  Each task then has just a slice of M(:,j), with fewer than Mvlen
// entries, so M(:,j) must be recognized as full in that case too.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// run_slice: C<M> += A where each vector of M is split between several tasks
//------------------------------------------------------------------------------

#define NROWS 10000
#define NCOLS 3

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Matrix_free (&C) ;                          \
    GrB_Matrix_free (&A) ;                          \
    GrB_Matrix_free (&M) ;                          \
}

static void run_slice (bool structural)
{
    GrB_Info info ;
    GrB_Matrix C = NULL, A = NULL, M = NULL ;

    printf ("test: [sliced full mask, %s]:\n",
        structural ? "structural" : "valued") ;

    OK (GrB_Matrix_new (&C, GrB_INT64, NROWS, NCOLS)) ;
    OK (GrB_Matrix_new (&A, GrB_INT64, NROWS, NCOLS)) ;
    OK (GrB_Matrix_new (&M, GrB_BOOL, NROWS, NCOLS)) ;
    OK (GrB_set (C, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (A, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (M, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (C, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_set (A, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;

    // M is full, and M(i,j) is true if i+j is even
    GrB_Index even_i [3] = { 0, NROWS-1, 2 }, odd_i [3] = { 1, NROWS-1, 2 } ;
    GrB_Index even_j [3] = { 0, NCOLS-1, 2 }, odd_j [3] = { 1, NCOLS-1, 2 } ;
    OK (GrB_Matrix_assign_BOOL (M, NULL, NULL, true, GrB_ALL, NROWS,
        GrB_ALL, NCOLS, NULL)) ;
    OK (GrB_Matrix_assign_BOOL (M, NULL, NULL, false, odd_i, GxB_STRIDE,
        even_j, GxB_STRIDE, NULL)) ;
    OK (GrB_Matrix_assign_BOOL (M, NULL, NULL, false, even_i, GxB_STRIDE,
        odd_j, GxB_STRIDE, NULL)) ;

    // A(i,j) = i+j+1 in every 101st row, starting at row 7
    GrB_Index rows_A [3] = { 7, NROWS-1, 101 } ;
    OK (GrB_Matrix_assign_INT64 (A, NULL, NULL, 0, rows_A, GxB_STRIDE,
        GrB_ALL, NCOLS, NULL)) ;
    OK (GrB_Matrix_apply_IndexOp_INT64 (A, NULL, NULL, GrB_ROWINDEX_INT64, A,
        1, NULL)) ;
    OK (GrB_Matrix_apply_IndexOp_INT64 (A, NULL, GrB_PLUS_INT64,
        GrB_COLINDEX_INT64, A, 0, NULL)) ;

    // C(i,j) = 1 in two of every three rows of A.  If C(i,j) exists, it is
    // modified in phase 1 of method 08n; otherwise, A(i,j) is inserted as a
    // pending tuple in phase 2.
    GrB_Index rows_C1 [3] = { 108, NROWS-1, 303 } ;
    GrB_Index rows_C2 [3] = { 209, NROWS-1, 303 } ;
    OK (GrB_Matrix_assign_INT64 (C, NULL, NULL, 1, rows_C1, GxB_STRIDE,
        GrB_ALL, NCOLS, NULL)) ;
    OK (GrB_Matrix_assign_INT64 (C, NULL, NULL, 1, rows_C2, GxB_STRIDE,
        GrB_ALL, NCOLS, NULL)) ;
    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_wait (M, GrB_MATERIALIZE)) ;

    OK (GrB_Matrix_assign (C, M, GrB_PLUS_INT64, A, GrB_ALL, NROWS,
        GrB_ALL, NCOLS, structural ? GrB_DESC_S : NULL)) ;

    // check the result
    GrB_Index nvals, nvals_expected = 0 ;
    for (int j = 0 ; j < NCOLS ; j++)
    {
        for (int i = 7, k = 0 ; i < NROWS ; i += 101, k++)
        {
            bool mij = structural || ((i+j) % 2 == 0) ;
            bool cij = (k % 3 != 0) ;
            int64_t c = 0 ;
            int64_t c_expected = (cij ? 1 : 0) + (mij ? (i+j+1) : 0) ;
            info = GrB_Matrix_extractElement_INT64 (&c, C, i, j) ;
            CHECK (info == ((cij || mij) ? GrB_SUCCESS : GrB_NO_VALUE)) ;
            CHECK (c == c_expected) ;
            if (cij || mij) nvals_expected++ ;
        }
    }
    OK (GrB_Matrix_nvals (&nvals, C)) ;
    CHECK (nvals == nvals_expected) ;
    printf ("test OK\n") ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test77 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                    \
    GxB_Context_free (&context) ;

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
    GxB_Context context = NULL ;

#if 0
    // enable the burble
    int burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 1, GxB_BURBLE)) ;
#endif

    //--------------------------------------------------------------------------
    // run with multiple threads and a tiny chunk size, so that M is sliced
    //--------------------------------------------------------------------------

    // 4 threads and the smallest chunk, so that M(:,j) is split between
    // tasks.  A context of its own leaves the global settings unchanged.
    OK (GxB_Context_new (&context)) ;
    OK (GxB_Context_set_INT32 (context, GxB_CONTEXT_NTHREADS, 4)) ;
    OK (GxB_Context_set_FP64 (context, GxB_CONTEXT_CHUNK, 1)) ;
    OK (GxB_Context_engage (context)) ;
    run_slice (false) ;
    run_slice (true) ;
    OK (GxB_Context_disengage (context)) ;
    OK (GxB_Context_free (&context)) ;

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

#if 0
    // restore the prior burble
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;
#endif

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test77:  all tests passed\n\n") ;
}

