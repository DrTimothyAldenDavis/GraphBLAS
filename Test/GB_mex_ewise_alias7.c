//------------------------------------------------------------------------------
// GB_mex_ewise_alias7: C<M> = A.*B, where M, A, and/or B can be aliased with C
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// If M, A, or B is the string 'C', then that matrix is C itself.

#include "GB_mex.h"

#define USAGE "C = GB_mex_ewise_alias7 (C, M, op, A, B, desc)"

#define FREE_ALL                            \
{                                           \
    FREE_DEEP_COPY ;                        \
    GrB_Matrix_free_(&M) ;                  \
    GrB_Matrix_free_(&A) ;                  \
    GrB_Matrix_free_(&B) ;                  \
    GrB_Descriptor_free_(&desc) ;           \
    GB_mx_put_global (true) ;               \
}

// get C (make a deep copy), and the matrices aliased with it
#define GET_DEEP_COPY                                                   \
{                                                                       \
    C = GB_mx_mxArray_to_Matrix (pargin [0], "C input", true, true) ;   \
    if (M_is_C) M = C ;                                                 \
    if (A_is_C) A = C ;                                                 \
    if (B_is_C) B = C ;                                                 \
}

#define FREE_DEEP_COPY                                                  \
{                                                                       \
    if (M_is_C) M = NULL ;                                              \
    if (A_is_C) A = NULL ;                                              \
    if (B_is_C) B = NULL ;                                              \
    GrB_Matrix_free_(&C) ;                                              \
}

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{

    bool malloc_debug = GB_mx_get_global (true) ;
    GrB_Matrix C = NULL, M = NULL, A = NULL, B = NULL ;
    GrB_Descriptor desc = NULL ;
    bool M_is_C = false, A_is_C = false, B_is_C = false ;

    // check inputs
    if (nargout > 1 || nargin < 5 || nargin > 6)
    {
        mexErrMsgTxt ("Usage: " USAGE) ;
    }

    // find the aliases
    M_is_C = mxIsChar (pargin [1]) ;
    A_is_C = mxIsChar (pargin [3]) ;
    B_is_C = mxIsChar (pargin [4]) ;

    GET_DEEP_COPY ;
    if (C == NULL)
    {
        FREE_ALL ;
        mexErrMsgTxt ("C failed") ;
    }

    // get M, A, and B (shallow copies), unless aliased with C
    if (!M_is_C)
    {
        M = GB_mx_mxArray_to_Matrix (pargin [1], "M input", false, false) ;
    }
    if (!A_is_C)
    {
        A = GB_mx_mxArray_to_Matrix (pargin [3], "A input", false, true) ;
    }
    if (!B_is_C)
    {
        B = GB_mx_mxArray_to_Matrix (pargin [4], "B input", false, true) ;
    }
    if (A == NULL || B == NULL || (M == NULL && !mxIsEmpty (pargin [1])))
    {
        FREE_ALL ;
        mexErrMsgTxt ("M, A, or B failed") ;
    }

    // get op
    bool user_complex = (Complex != GxB_FC64) && (C->type == Complex) ;
    GrB_BinaryOp op ;
    if (!GB_mx_mxArray_to_BinaryOp (&op, pargin [2], "op",
        C->type, user_complex) || op == NULL)
    {
        FREE_ALL ;
        mexErrMsgTxt ("op failed") ;
    }

    // get desc
    if (!GB_mx_mxArray_to_Descriptor (&desc, PARGIN (5), "desc"))
    {
        FREE_ALL ;
        mexErrMsgTxt ("desc failed") ;
    }

    // C<M> = A.*B
    METHOD (GrB_Matrix_eWiseMult_BinaryOp_(C, M, NULL, op, A, B, desc)) ;

    // return C as a struct and free the GraphBLAS C
    pargout [0] = GB_mx_Matrix_to_mxArray (&C, "C output", true) ;

    FREE_ALL ;
}

