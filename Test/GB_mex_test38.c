//------------------------------------------------------------------------------
// GB_mex_test38: misc tests
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_mex.h"
#include "GB_mex_errors.h"
#include "../Source/werk/include/GB_werk.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    mxFree (W) ; W = NULL ;             \
    GrB_Vector_free (&V) ;              \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&B) ;              \
    GrB_Matrix_free (&P) ;              \
}

#define GET_DEEP_COPY ;
#define FREE_DEEP_COPY ;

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
    GrB_Matrix A = NULL, B = NULL, P = NULL ;
    GrB_Vector V = NULL ;
    uint32_t *W = NULL ;
    bool malloc_debug = GB_mx_get_global (true) ;
    GB_WERK ("GB_mex_test38") ;

    //--------------------------------------------------------------------------
    // create a test matrix
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&A, GrB_FP64, 10, 10)) ;

    double x = 1 ;
    for (int64_t i = 0 ; i < 9 ; i++)
    {
        OK (GrB_Matrix_setElement_FP64 (A, x, i, i)) ;
        x = x*1.2 ;
        OK (GrB_Matrix_setElement_FP64 (A, x, i, i+1)) ;
        x = x*1.2 ;
        OK (GrB_Matrix_setElement_FP64 (A, x, i+1, i)) ;
        x = x*1.2 ;
    }

    OK (GrB_Matrix_setElement_FP64 (A, x, 9, 9)) ;
    x = x - 1000 ;
    OK (GrB_Matrix_setElement_FP64 (A, x, 5, 2)) ;
    OK (GxB_print (A, 5)) ;

    //--------------------------------------------------------------------------
    // test convert_int with pending tuples
    //--------------------------------------------------------------------------

    int expected = GrB_SUCCESS ;
    OK (GB_convert_int (NULL, false, false, false, true)) ;
    OK (GB_convert_int (A, false, false, false, true)) ;
    OK (GxB_print (A, 5)) ;
    OK (GrB_wait (A, GrB_MATERIALIZE)) ;
    OK (GxB_print (A, 5)) ;

    //--------------------------------------------------------------------------
    // test 32-bit cumsum with integer overflow
    //--------------------------------------------------------------------------

    uint32_t n = 1000000 ;
    W = mxMalloc (n * sizeof (uint32_t)) ;
    for (int k = 0 ; k < n ; k++)
    {
        W [k] = UINT32_MAX ;
    }

    int64_t kresult ;
    bool ok ;

    ok = GB_cumsum (W, true, n, NULL, 1, GB_ARENA_TEST, Werk) ;
    CHECK (!ok) ;
    ok = GB_cumsum (W, true, n, NULL, 4, GB_ARENA_TEST, Werk) ;
    CHECK (!ok) ;

    ok = GB_cumsum (W, true, n, &kresult, 1, GB_ARENA_TEST, Werk) ;
    CHECK (!ok) ;
    ok = GB_cumsum (W, true, n, &kresult, 4, GB_ARENA_TEST, Werk) ;
    CHECK (!ok) ;

    //--------------------------------------------------------------------------
    // test GB_index methods
    //--------------------------------------------------------------------------

    ok = GB_determine_p_is_32 (true, INT64_MAX / 4) ;
    CHECK (!ok) ;

    OK (GB_convert_int (A, true, true, true, true)) ;
    OK (GrB_set (A, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_set (A, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GxB_print (A, 5)) ;
    int64_t save = A->vlen ;
    A->vlen = GrB_INDEX_MAX ;

    if (A->i_is_32)
    {
        // matrix is too large for 32-bit integers:
        expected = GrB_INVALID_OBJECT ;
        ERR (GB_valid_matrix (A)) ;
        ERR (GxB_print (A, 5)) ;
    }
    else
    {
        // matrix is OK with 64-bit integers
        OK (GB_valid_matrix (A)) ;
        OK (GxB_print (A, 5)) ;
    }

    A->vlen = save ;
    OK (GB_valid_matrix (A)) ;
    OK (GxB_print (A, 5)) ;

    // index out of range:
    uint32_t *Ai = A->i ;
    save = Ai [0] ;
    Ai [0] = 1000 ;
    expected = GrB_INVALID_OBJECT ;
    ERR (GxB_print (A, 5)) ;
    Ai [0] = save ;
    OK (GxB_print (A, 5)) ;

    //--------------------------------------------------------------------------
    // test GB_new_bix
    //--------------------------------------------------------------------------

    // matrix is too large for 32-bit integers
    expected = GrB_INVALID_VALUE ;
    ERR (GB_new_bix (&B, GrB_FP64, INT64_MAX / 4, INT64_MAX / 4, GB_ph_null,
        true, GxB_HYPERSPARSE, false, 0.1, 2, 2, true, true,
        true, true, true, GB_ARENA_TEST, GB_ARENA_TEST)) ;
    CHECK (B == NULL) ;

    //--------------------------------------------------------------------------
    // test GrB_Matrix_sort with A == P (not supported)
    //--------------------------------------------------------------------------

    expected = GrB_NOT_IMPLEMENTED ;
    GrB_Matrix_free (&A) ;
    OK (GrB_Matrix_new (&A, GrB_INT64, 10, 10)) ;
    ERR (GxB_Matrix_sort (NULL, A, GrB_LT_FP64, A, NULL)) ;

    //--------------------------------------------------------------------------
    // test GxB_Matrix_sort when A has a zombie and a pending tuple
    //--------------------------------------------------------------------------

    for (int by_col = 0 ; by_col <= 1 ; by_col++)
    {
        // kind 0: sort A in place, 1: C = sort (A), 2: return just P
        for (int kind = 0 ; kind <= 2 ; kind++)
        {
            // the first vector of A is [9 . 7 6], and the 2nd is [. 1 . .]
            GrB_Matrix_free (&A) ;
            OK (GrB_Matrix_new (&A, GrB_INT64, 4, 4)) ;
            OK (GrB_set (A, by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
                GrB_STORAGE_ORIENTATION_HINT)) ;
            OK (GrB_set (A, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
            GrB_Index I [4] = { 0, 1, 2, 3 }, J [4] = { 0, 0, 0, 0 } ;
            int64_t X [4] = { 9, 8, 7, 6 } ;
            OK (GrB_Matrix_build_INT64 (A, by_col ? I : J, by_col ? J : I, X,
                4, NULL)) ;
            OK (GrB_Matrix_removeElement (A, by_col ? 1 : 0, by_col ? 0 : 1)) ;
            OK (GrB_Matrix_setElement_INT64 (A, 1, 1, 1)) ;
            CHECK (GB_ZOMBIES (A)) ;
            CHECK (GB_PENDING (A)) ;

            // sort each vector of A
            OK (GrB_Matrix_new (&B, GrB_INT64, 4, 4)) ;
            OK (GxB_Matrix_sort ((kind == 0) ? A : (kind == 1) ? B : NULL,
                (kind == 2) ? B : NULL, GrB_LT_INT64, A,
                by_col ? GrB_DESC_T0 : NULL)) ;
            GrB_Matrix R = (kind == 0) ? A : B ;

            // check the result
            int64_t sorted [2][3] = { { 6, 7, 9 }, { 3, 2, 0 } } ;
            GrB_Index rnvals ;
            int64_t r ;
            OK (GrB_Matrix_nvals (&rnvals, R)) ;
            CHECK (rnvals == 4) ;
            for (int k = 0 ; k < 3 ; k++)
            {
                info = GrB_Matrix_extractElement_INT64 (&r, R, by_col ? k : 0,
                    by_col ? 0 : k) ;
                CHECK (info == GrB_SUCCESS && r == sorted [kind == 2][k]) ;
            }
            info = GrB_Matrix_extractElement_INT64 (&r, R, by_col ? 0 : 1,
                by_col ? 1 : 0) ;
            CHECK (info == GrB_SUCCESS && r == 1) ;
            GrB_Matrix_free (&B) ;
        }
    }

    //--------------------------------------------------------------------------
    // test GxB_Vector_sort when V has a zombie and a pending tuple
    //--------------------------------------------------------------------------

    // V is [9 . 7 6 1], where V(1) is a zombie and V(4) is a pending tuple
    OK (GrB_Vector_new (&V, GrB_INT64, 5)) ;
    OK (GrB_set (V, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    GrB_Index VI [4] = { 0, 1, 2, 3 } ;
    int64_t VX [4] = { 9, 8, 7, 6 } ;
    OK (GrB_Vector_build_INT64 (V, VI, VX, 4, NULL)) ;
    OK (GrB_Vector_removeElement (V, 1)) ;
    OK (GrB_Vector_setElement_INT64 (V, 1, 4)) ;
    CHECK (GB_ZOMBIES (V)) ;
    CHECK (GB_PENDING (V)) ;

    // sort V in place
    OK (GxB_Vector_sort (V, NULL, GrB_LT_INT64, V, NULL)) ;

    // check the result
    int64_t vsorted [4] = { 1, 6, 7, 9 } ;
    GrB_Index vnvals ;
    OK (GrB_Vector_nvals (&vnvals, V)) ;
    CHECK (vnvals == 4) ;
    for (int k = 0 ; k < 4 ; k++)
    {
        int64_t v ;
        info = GrB_Vector_extractElement_INT64 (&v, V, k) ;
        CHECK (info == GrB_SUCCESS && v == vsorted [k]) ;
    }
    GrB_Vector_free (&V) ;

    //--------------------------------------------------------------------------
    // test GxB_*_extractTuples_Vector with I == A (not supported)
    //--------------------------------------------------------------------------

    OK (GrB_Vector_new (&V, GrB_INT64, 10)) ;
    ERR (GxB_Vector_extractTuples_Vector (V, V, V, NULL)) ;
    ERR (GxB_Matrix_extractTuples_Vector (V, V, V, A, NULL)) ;

    //--------------------------------------------------------------------------
    // test GrB_apply and GxB_Matrix_sort with a transpose of a huge matrix
    //--------------------------------------------------------------------------

    // This is a regression test for a bug that forced workspaces to be bitmap.
    // GB_apply and GB_sort (if C is NULL) transpose A into a new header.  If
    // that header keeps its initial bitmap_switch of zero, GB_transpose
    // converts it to bitmap, which needs 2^58 bytes for this matrix.

    GrB_Index nbig = (1UL << 29), nvals ;
    int64_t p ;

    for (int A_by_col = 0 ; A_by_col <= 1 ; A_by_col++)
    {
        // A has 3 entries: A(5,100) = 1, A(5,7) = 2, and A(9,7) = 1.5
        GrB_Matrix_free (&A) ;
        OK (GrB_Matrix_new (&A, GrB_FP64, nbig, nbig)) ;
        OK (GrB_set (A, A_by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
            GrB_STORAGE_ORIENTATION_HINT)) ;
        OK (GrB_Matrix_setElement_FP64 (A, 1  , 5, 100)) ;
        OK (GrB_Matrix_setElement_FP64 (A, 2  , 5, 7)) ;
        OK (GrB_Matrix_setElement_FP64 (A, 1.5, 9, 7)) ;
        OK (GrB_wait (A, GrB_MATERIALIZE)) ;

        for (int B_by_col = 0 ; B_by_col <= 1 ; B_by_col++)
        {
            for (int A_trans = 0 ; A_trans <= 1 ; A_trans++)
            {
                // B = -A or -A'
                OK (GrB_Matrix_new (&B, GrB_FP64, nbig, nbig)) ;
                OK (GrB_set (B, B_by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
                    GrB_STORAGE_ORIENTATION_HINT)) ;
                OK (GrB_Matrix_apply (B, NULL, NULL, GrB_AINV_FP64, A,
                    A_trans ? GrB_DESC_T0 : NULL)) ;
                OK (GrB_Matrix_nvals (&nvals, B)) ;
                CHECK (nvals == 3) ;
                OK (GrB_Matrix_extractElement_FP64 (&x, B,
                    A_trans ? 7 : 9, A_trans ? 9 : 7)) ;
                CHECK (x == -1.5) ;
                GrB_Matrix_free (&B) ;
            }
        }

        // sort the rows of A, returning just P
        OK (GrB_Matrix_new (&P, GrB_INT64, nbig, nbig)) ;
        OK (GxB_Matrix_sort (NULL, P, GrB_LT_FP64, A, NULL)) ;
        OK (GrB_Matrix_nvals (&nvals, P)) ;
        CHECK (nvals == 3) ;
        OK (GrB_Matrix_extractElement_INT64 (&p, P, 5, 0)) ;
        CHECK (p == 100) ;
        OK (GrB_Matrix_extractElement_INT64 (&p, P, 5, 1)) ;
        CHECK (p == 7) ;

        // sort the columns of A, returning just P
        OK (GxB_Matrix_sort (NULL, P, GrB_LT_FP64, A, GrB_DESC_T0)) ;
        OK (GrB_Matrix_nvals (&nvals, P)) ;
        CHECK (nvals == 3) ;
        OK (GrB_Matrix_extractElement_INT64 (&p, P, 0, 7)) ;
        CHECK (p == 9) ;
        OK (GrB_Matrix_extractElement_INT64 (&p, P, 1, 7)) ;
        CHECK (p == 5) ;
        GrB_Matrix_free (&P) ;
    }

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test38:  all tests passed\n\n") ;
}

