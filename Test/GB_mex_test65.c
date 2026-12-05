//------------------------------------------------------------------------------
// GB_mex_test65: index binary op with empty theta
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier, GxB_BinaryOp_new_IndexOp binds an empty
// GrB_Scalar theta without checking that it has an entry: it reads theta->x. A
// new or cleared empty scalar (x == NULL) crashes; a GrB_Scalar_dup of one
// (which allocates x) binds whatever that array holds.  GrB_apply with an
// IndexUnaryOp returns GrB_EMPTY_OBJECT for an empty thunk.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// add_theta: function for an index binary operator
//------------------------------------------------------------------------------

void add_theta (double *z, const double *x, GrB_Index ix, GrB_Index jx,
    const double *y, GrB_Index iy, GrB_Index jy, const double *theta) ;

void add_theta (double *z, const double *x, GrB_Index ix, GrB_Index jx,
    const double *y, GrB_Index iy, GrB_Index jy, const double *theta)
{
    (*z) = (*x) + (*y) + (*theta) ;
}

//------------------------------------------------------------------------------
// GB_mex_test64 mexFunction
//------------------------------------------------------------------------------

#undef FREE_ALL
#define FREE_ALL                        \
{                                       \
    GxB_IndexBinaryOp_free (&idxop) ;   \
    GrB_BinaryOp_free (&binop) ;        \
    GrB_Scalar_free (&theta) ;          \
    GrB_Scalar_free (&empty) ;          \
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

    GxB_IndexBinaryOp idxop = NULL ;
    GrB_BinaryOp binop = NULL ;
    GrB_Scalar empty = NULL, theta = NULL ;

    int ver [3] ;
    OK (GrB_get (GrB_GLOBAL, &ver [0], GrB_LIBRARY_VER_MAJOR)) ;
    OK (GrB_get (GrB_GLOBAL, &ver [1], GrB_LIBRARY_VER_MINOR)) ;
    OK (GrB_get (GrB_GLOBAL, &ver [2], GrB_LIBRARY_VER_PATCH)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d\n", ver [0], ver [1], ver [2]) ;

    //--------------------------------------------------------------------------
    // attempt to create an index binary op with an empty theta
    //--------------------------------------------------------------------------

    for (int new_scalar = 0 ; new_scalar <= 1 ; new_scalar++)
    {

        // create the index binary op
        OK (GxB_IndexBinaryOp_new (&idxop,
            (GxB_index_binary_function) add_theta,
            GrB_FP64, GrB_FP64, GrB_FP64, GrB_FP64, NULL, NULL)) ;

        // create the theta scalar (in one of 2 ways)
        OK (GrB_Scalar_new (&theta, GrB_FP64)) ;
        if (!new_scalar)
        {
            empty = theta ;
            OK (GrB_Scalar_dup (&theta, empty)) ;
            OK (GrB_Scalar_free (&empty)) ;
        }

        // ensure the scalar is empty, and report what kind it is
        GrB_Index nvals ;
        OK (GrB_Scalar_nvals (&nvals, theta)) ;
        printf ("theta: %s scalar, nvals %d\n",
            new_scalar ? "new" : "dup of an empty", (int) nvals) ;

        // attempt to create a binaryop, which should fail
        GrB_Info info = GxB_BinaryOp_new_IndexOp (&binop, idxop, theta) ;
        printf ("GxB_BinaryOp_new_IndexOp returned %d\n", info) ;
        CHECK (info == GrB_EMPTY_OBJECT) ;
        CHECK (binop == NULL) ;

        FREE_ALL ;
    }

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    GB_mx_put_global (true) ;
}

