//------------------------------------------------------------------------------
// GB_mex_rdiv2: compute C=A*B with the rdiv2 operator
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// This is for testing only.  See GrB_mxm instead.  Returns a plain built-in
// matrix, in double.  The semiring is plus-rdiv2 where plus is the 
// built-in GrB_PLUS_FP64 operator, and rdiv2 is z=y/x with y float and x
// double.  The input matrix B is typecasted here to GrB_FP32.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#define USAGE "[C, inplace] = GB_mex_rdiv2 (A, B, atrans, btrans, axb_method, flipxy, C_scalar)"

#define FREE_ALL                            \
{                                           \
    GrB_Matrix_free_(&A) ;                  \
    GrB_Matrix_free_(&B) ;                  \
    GrB_Matrix_free_(&B64) ;                \
    GrB_Matrix_free_(&C) ;                  \
    GrB_Matrix_free_(&T) ;                  \
    GrB_Matrix_free_(&MT) ;                 \
    GrB_BinaryOp_free_(&My_rdiv2) ;         \
    GrB_Semiring_free_(&My_plus_rdiv2) ;    \
    GxB_Context_disengage (NULL) ;          \
    GxB_Context_free (&Context) ;           \
    GB_mx_put_global (true) ;               \
}

//------------------------------------------------------------------------------

GrB_Info info ;
bool malloc_debug = false ;
bool ignore = false, ignore1 = false, ignore2 = false ;
bool atranspose = false ;
bool btranspose = false ;
GrB_Matrix A = NULL, B = NULL, B64 = NULL, C = NULL, T = NULL, MT = NULL ;
int64_t anrows = 0 ;
int64_t ancols = 0 ;
int64_t bnrows = 0 ;
int64_t bncols = 0 ;
int AxB_method = GxB_DEFAULT ;
bool flipxy = false ;
bool done_in_place = false ;
double C_scalar = 0 ;

GxB_Context Context = NULL ;

GrB_Info axb (GB_Werk Werk) ;

GrB_Semiring My_plus_rdiv2 = NULL ;
GrB_BinaryOp My_rdiv2 = NULL ;

 void my_rdiv2 (double *z, const double *x, const float *y) ;

 void my_rdiv2 (double *z, const double *x, const float *y)
 {
     (*z) = (*y) / (*x) ;
 }

#define MY_RDIV2                                                \
"void my_rdiv2 (double *z, const double *x, const float *y)\n"  \
"{\n"                                                           \
"    (*z) = (*y) / (*x) ;\n"                                    \
"}"

//------------------------------------------------------------------------------

GrB_Info axb (GB_Werk Werk)
{
    // create the rdiv2 operator
//  info = GrB_BinaryOp_new (&My_rdiv2,
//      (GxB_binary_function) my_rdiv2, GrB_FP64, GrB_FP64, GrB_FP32);
    info = GxB_BinaryOp_new (&My_rdiv2,
        (GxB_binary_function) my_rdiv2, GrB_FP64, GrB_FP64, GrB_FP32,
        "my_rdiv2", MY_RDIV2) ;

    GrB_BinaryOp_wait_(My_rdiv2, GrB_MATERIALIZE) ;
    if (info != GrB_SUCCESS) return (info) ;
    info = GrB_Semiring_new (&My_plus_rdiv2, GxB_PLUS_FP64_MONOID, My_rdiv2) ;
    if (info != GrB_SUCCESS)
    {
        GrB_BinaryOp_free_(&My_rdiv2) ;
        return (info) ;
    }

    bool do_in_place = (C_scalar != 0) ;
    C = NULL ;

    if (do_in_place)
    {
        // construct the result matrix and fill it with the scalar
        uint64_t cnrows = anrows ;
        uint64_t cncols = bncols ;
        info = GxB_Matrix_new_arena (&C, GrB_FP64, cnrows, cncols,
            GB_ARENA_TEST, GB_ARENA_TEST) ;
        if (info != GrB_SUCCESS)
        {
            GrB_BinaryOp_free_(&My_rdiv2) ;
            GrB_Semiring_free_(&My_plus_rdiv2) ;
            return (info) ;
        }
        info = GrB_Matrix_assign_FP64_(C, NULL, NULL, C_scalar,
            GrB_ALL, cnrows, GrB_ALL, cncols, NULL) ;
        if (info != GrB_SUCCESS) 
        {
            GrB_BinaryOp_free_(&My_rdiv2) ;
            GrB_Semiring_free_(&My_plus_rdiv2) ;
            GrB_Matrix_free_(&C) ;
            return (info) ;
        }
    }

    GB_matrix_header_new (&T, GB_ARENA_TEST, GB_ARENA_TEST) ;
    GB_matrix_header_new (&MT, GB_ARENA_TEST, GB_ARENA_TEST) ;
    if (T == NULL || MT == NULL)
    {
        GrB_BinaryOp_free_(&My_rdiv2) ;
        GrB_Semiring_free_(&My_plus_rdiv2) ;
        GrB_Matrix_free_(&C) ;
        GrB_Matrix_free_(&T) ;
        GrB_Matrix_free_(&MT) ;
        return (GrB_OUT_OF_MEMORY) ;
    }

    // C = A*B or C += A*B
    info = GB_AxB_meta (T, C,  // can be done in place if C != NULL
        false,      // C_replace
        true,       // CSC
        MT,         // no MT returned
        &ignore1,   // M_transposed will be false
        NULL,       // no Mask
        false,      // mask not complemented
        false,      // mask not structural
        (do_in_place) ? GrB_PLUS_FP64 : NULL,   // accum
        A, B,
        My_plus_rdiv2,
        atranspose,
        btranspose,
        flipxy,
        &ignore,    // mask_applied
        &done_in_place,
        AxB_method,
        true,       // do the sort
        NULL,
        Werk) ;

    if (info == GrB_SUCCESS)
    {
        if (done_in_place != do_in_place)
        {
//          mexErrMsgTxt ("failure: not in place as expected\n") ;
        }
        if (!done_in_place)
        {
            GrB_Matrix_free_(&C) ;
            info = GxB_Matrix_dup_arena (&C, T, GB_ARENA_TEST, GB_ARENA_TEST) ;
        }
    }

    if (info != GrB_SUCCESS)
    {
        GrB_Matrix_free_(&C) ;
    }
    GrB_Matrix_free_(&T) ;
    GrB_Matrix_free_(&MT) ;
    GrB_BinaryOp_free_(&My_rdiv2) ;
    GrB_Semiring_free_(&My_plus_rdiv2) ;
    return (info) ;
}

//------------------------------------------------------------------------------

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{

    info = GrB_SUCCESS ;
    malloc_debug = GB_mx_get_global (true) ;
    ignore = false ;
    ignore1 = false ;
    ignore2 = false ;
    A = NULL ;
    B = NULL ;
    B64 = NULL ;
    C = NULL ;

    My_rdiv2 = NULL ;
    My_plus_rdiv2 = NULL ;

    GB_WERK (USAGE) ;

    // check inputs
    if (nargout > 2 || nargin < 2 || nargin > 7)
    {
        mexErrMsgTxt ("Usage: " USAGE) ;
    }

    GxB_Context_new (&Context) ;
    GxB_Context_engage (Context) ;
    GxB_print (Context, 5) ;
    GxB_Context_set_INT (Context, GB_ARENA_TEST, GxB_ARENA_DATA) ;
    GxB_Context_set_INT (Context, GB_ARENA_TEST, GxB_ARENA_HEADER) ;

    #define GET_DEEP_COPY ;
    #define FREE_DEEP_COPY ;

    // get A and B64
    A = GB_mx_mxArray_to_Matrix (pargin [0], "A", false, true) ;
    B64 = GB_mx_mxArray_to_Matrix (pargin [1], "B", false, true) ;
    if (A == NULL || B64 == NULL)
    {
        FREE_ALL ;
        mexErrMsgTxt ("failed") ;
    }

    if (!A->is_csc || !B64->is_csc)
    {
        mexErrMsgTxt ("A and B must be in CSC format") ;
    }

    // get the atranspose option
    GET_SCALAR (2, bool, atranspose, false) ;

    // get the btranspose option
    GET_SCALAR (3, bool, btranspose, false) ;

    // get the axb_method
    // 0 or not present: default
    // 7081: Gustavson
    // 7083: dot
    // 7084: hash
    // 7085: saxpy
    GET_SCALAR (4, int, AxB_method, GxB_DEFAULT) ;

    if (! ((AxB_method == GxB_DEFAULT) ||
        (AxB_method == GxB_AxB_GUSTAVSON) ||
        (AxB_method == GxB_AxB_HASH) ||
        (AxB_method == GxB_AxB_SAXPY) ||
        (AxB_method == GxB_AxB_DOT)))
    {
        mexErrMsgTxt ("unknown method") ;
    }

    // get the flipxy option
    GET_SCALAR (5, bool, flipxy, false) ;

    // get the C_scalar
    GET_SCALAR (6, double, C_scalar, 0) ;

    // determine the dimensions
    anrows = (atranspose) ? GB_NCOLS (A) : GB_NROWS (A) ;
    ancols = (atranspose) ? GB_NROWS (A) : GB_NCOLS (A) ;
    bnrows = (btranspose) ? GB_NCOLS (B64) : GB_NROWS (B64) ;
    bncols = (btranspose) ? GB_NROWS (B64) : GB_NCOLS (B64) ;
    if (ancols != bnrows)
    {
        FREE_ALL ;
        mexErrMsgTxt ("invalid dimensions") ;
    }

    if (atranspose && btranspose && C_scalar != 0)
    {
        C_scalar = 0 ;
    }

    // convert B64 (double) to B (float)
    GrB_Matrix_new (&B, GrB_FP32, bnrows, bncols) ;
    GrB_Matrix_assign_(B, NULL, NULL, B64, GrB_ALL, 0, GrB_ALL, 0, NULL) ;

    // B must be completed
    GrB_Matrix_wait (B, GrB_MATERIALIZE) ;

    METHOD (axb (Werk)) ;

    // return C
    pargout [0] = GB_mx_Matrix_to_mxArray (&C, "C AxB result", false) ;
    pargout [1] = mxCreateDoubleScalar ((double) done_in_place) ;

    int64_t stats [GB_STATS_SIZE] ;
    info = GxB_Context_get_VOID (Context, (void *) stats, GxB_CONTEXT_STATS) ;
    if (info == GrB_SUCCESS)
    {
        printf ("kernel counts:\n"
            "%10d factory\n"
            "%10d cpu jit\n"
            "%10d cpu prejit\n"
            "%10d generic\n"
            "%10d cuda factory\n"
            "%10d cuda jit\n"
            "%10d cuda prejit\n",
            stats [0],
            stats [1],
            stats [2],
            stats [3],
            stats [4],
            stats [5],
            stats [6]) ;
    }

    GxB_Context_fprint (Context, "Context for rdiv2", 5, NULL) ;
    GxB_Context_set_INT (Context, 0, GxB_CONTEXT_STATS) ;
    GxB_Context_fprint (Context, "Context for rdiv2 (cleared)", 5, NULL) ;

    GxB_Context_get_VOID (Context, (void *) stats, GxB_CONTEXT_STATS) ;
    for (int k = 0 ; k < GB_STATS_SIZE ; k++)
    {
        CHECK (stats [k] == 0) ;
    }

    GxB_Context_fprint (Context, "Context for rdiv2", 5, NULL) ;

    GxB_Context_disengage (NULL) ;

    info = GxB_Context_get_VOID (GxB_CONTEXT_WORLD, (void *) stats,
        GxB_CONTEXT_STATS) ;
    printf ("info: %d\n", info) ;
    CHECK (info == GrB_SUCCESS) ;
    int64_t tot = 0 ;
    for (int k = 0 ; k < GB_STATS_SIZE ; k++)
    {
        tot += stats [k] ;
    }
    #ifdef GBCOVER
    CHECK (tot > 0) ;
    #else
    CHECK (tot == 0) ;
    #endif

    info = GxB_Context_set_INT (GxB_CONTEXT_WORLD, 0, GxB_CONTEXT_STATS) ;
    CHECK (info == GrB_SUCCESS) ;
    GxB_Context_fprint (GxB_CONTEXT_WORLD, "World", 5, NULL) ;

    info = GxB_Context_get_VOID (GxB_CONTEXT_WORLD, (void *) stats,
        GxB_CONTEXT_STATS) ;
    printf ("info: %d\n", info) ;
    CHECK (info == GrB_SUCCESS) ;
    for (int k = 0 ; k < GB_STATS_SIZE ; k++)
    {
        CHECK (stats [k] == 0) ;
    }

    FREE_ALL ;
}

