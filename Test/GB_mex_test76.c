//------------------------------------------------------------------------------
// GB_mex_test76: test GxB_Matrix_sort when A has zombies and pending tuples
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&B) ;              \
    GrB_Vector_free (&V) ;              \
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
    GrB_Matrix A = NULL, B = NULL ;
    GrB_Vector V = NULL ;

#if 0
    // enable the burble
    int burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 1, GxB_BURBLE)) ;
#endif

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

            OK (GxB_Matrix_fprint (R, "R result", 5, NULL)) ;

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

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

#if 0
    // restore the prior burble
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;
#endif

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test76:  all tests passed\n\n") ;
}

