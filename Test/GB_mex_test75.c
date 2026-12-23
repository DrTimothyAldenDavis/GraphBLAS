//------------------------------------------------------------------------------
// GB_mex_test75: test C(:,:) = scalar when C has a zombie and is jumbled
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&C) ;              \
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
    GrB_Matrix C = NULL ;

#if 0
    // enable the burble
    int burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 1, GxB_BURBLE)) ;
#endif

    //--------------------------------------------------------------------------
    // test C(:,:) = scalar when C has a zombie and is jumbled
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&C, GrB_INT32, 4, 4)) ;
    OK (GrB_set (C, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    for (int k = 0 ; k < 4 ; k++)
    {
        OK (GrB_Matrix_setElement_INT32 (C, k, k, 0)) ;
    }
    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_removeElement (C, 1, 0)) ;
    CHECK (C->nzombies == 1) ;
    C->jumbled = true ;
    OK (GrB_Matrix_assign_INT32 (C, NULL, NULL, 5, GrB_ALL, 4, GrB_ALL, 4,
        NULL)) ;
    OK (GxB_Matrix_fprint (C, "C output", 5, NULL)) ;
    CHECK (C->nzombies == 0) ;
    CHECK (!(C->jumbled)) ;
    GrB_Index cnvals = 0 ;
    OK (GrB_Matrix_nvals (&cnvals, C)) ;
    CHECK (cnvals == 16) ;

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

#if 0
    // restore the prior burble
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;
#endif

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test75:  all tests passed\n\n") ;
}

