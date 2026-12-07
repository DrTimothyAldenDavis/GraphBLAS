//------------------------------------------------------------------------------
// GB_mex_test73: test printing of mangled matrices
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// GB_mex_test73 mexFuncion
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                \
{                               \
    GrB_Matrix_free (&A) ;      \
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
    GrB_Matrix A = NULL ;

    //--------------------------------------------------------------------------
    // create and print a mangled matrix
    //--------------------------------------------------------------------------

    OK (GB_mx_random_matrix (&A, false, false, 100, 100, 10, 1, false)) ;

    OK (GxB_Matrix_fprint (A, "A valid", 1, NULL)) ;

    int expected = GrB_INVALID_OBJECT ;

    uint64_t x_mem = A->x_mem ;
    uint64_t memsize = GB_memsize (x_mem) ;
    int arena = GB_arena (x_mem) ;
    A->x_mem = GB_mem (arena, memsize/2) ;

    ERR (GxB_Matrix_fprint (A, "A mangled (A->x too small)", 1, NULL)) ;

    // restore the matrix
    A->x_mem = x_mem ;
    OK (GxB_Matrix_fprint (A, "A valid again", 1, NULL)) ;

    uint64_t nvals = A->nvals ;
    A->nvals = 2 ;

    ERR (GxB_Matrix_fprint (A, "A mangled (invalid A->nvals)", 1, NULL)) ;

    A->nvals = nvals ;
    OK (GxB_Matrix_fprint (A, "A valid again", 1, NULL)) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

