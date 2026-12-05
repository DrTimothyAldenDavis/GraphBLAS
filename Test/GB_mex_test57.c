//------------------------------------------------------------------------------
// GB_mex_test57: per-matrix integer hints persist across operations
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In v10.5.3, a GxB_*_pack_* whose secure import check fails frees the object
// it was packing into, so the caller's handle dangles.   This test checks that
// condition.

// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// pack_matrix
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Matrix_free (&A) ;                          \
    if (Ap != NULL) { mxFree (Ap) ; } Ap = NULL ;   \
    if (Aj != NULL) { mxFree (Aj) ; } Aj = NULL ;   \
    if (Ax != NULL) { mxFree (Ax) ; } Ax = NULL ;   \
}

// Pack 2 entries into a 2-by-2 Matrix; bad = 1 puts the second in column 7
static void pack_matrix (int bad, GrB_Descriptor desc, const char *label)
{
    GrB_Info info ;
    GrB_Matrix A = NULL ;
    uint64_t *Ap = NULL ;
    uint64_t *Aj = NULL ;
    double *Ax = NULL ;

    // construct the problem
    OK (GrB_Matrix_new (&A, GrB_FP64, 2, 2)) ;
    OK (GrB_Matrix_setElement_FP64 (A, 5.0, 0, 0)) ;
    OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
    Ap = mxMalloc (3 * sizeof (uint64_t)) ; 
    Aj = mxMalloc (2 * sizeof (uint64_t)) ;
    Ax = mxMalloc (2 * sizeof (double)) ;

    Ap[0] = 0 ; Ap[1] = 1 ; Ap[2] = 2 ;
    Aj[0] = 0 ; Aj[1] = bad ? 7 : 1 ;
    Ax[0] = 1 ; Ax[1] = 2 ;

    // pack Ap, Aj, and Ax into the matrix A
    info = GxB_Matrix_pack_CSR (A, &Ap, &Aj, (void **) &Ax,
        3 * sizeof (uint64_t), 2 * sizeof (uint64_t), 2 * sizeof (double),
        false, false, desc) ;
    printf ("%-34s info %5d, arrays %s\n", label, (int) info,
        (Ap == NULL && Aj == NULL && Ax == NULL) ? "taken" : "kept") ;

    // check results
    CHECK ((Ap != NULL) == bad) ;
    CHECK ((Aj != NULL) == bad) ;
    CHECK ((Ax != NULL) == bad) ;
    CHECK (bad ? (info == GrB_INVALID_OBJECT) : (info == GrB_SUCCESS)) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// pack_vector
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Vector_free (&v) ;                          \
    if (vi != NULL) { mxFree (vi) ; } vi = NULL ;   \
    if (vx != NULL) { mxFree (vx) ; } vx = NULL ;   \
}

static void pack_vector (int bad, GrB_Descriptor desc, const char *label)
{
    GrB_Info info ;
    GrB_Vector v = NULL ;
    uint64_t *vi = NULL ;
    double *vx = NULL ;

    // construct the problem
    OK (GrB_Vector_new (&v, GrB_FP64, 4)) ;
    OK (GrB_Vector_setElement_FP64 (v, 5.0, 0)) ;
    OK (GrB_Vector_wait (v, GrB_MATERIALIZE)) ;
    vi = mxMalloc (2 * sizeof (uint64_t)) ;
    vx = mxMalloc (2 * sizeof (double)) ;
    vi[0] = 0 ; vi[1] = bad ? 9 : 3 ;
    vx[0] = 1 ; vx[1] = 2 ;

    // pack vi and vx into the vector v
    info = GxB_Vector_pack_CSC (v, &vi, (void **) &vx, 2 * sizeof (uint64_t),
        2 * sizeof (double), false, 2, false, desc) ;
    printf ("%-34s info %5d, arrays %s\n", label, (int) info,
        (vi == NULL && vx == NULL) ? "taken" : "kept") ;

    // check results
    CHECK ((vi != NULL) == bad) ;
    CHECK ((vx != NULL) == bad) ;
    CHECK (bad ? (info == GrB_INVALID_OBJECT) : (info == GrB_SUCCESS)) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test57 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Matrix_free (&A) ;                          \
    GrB_Descriptor_free (&desc) ;                   \
    if (Ap != NULL) { mxFree (Ap) ; } Ap = NULL ;   \
    if (Aj != NULL) { mxFree (Aj) ; } Aj = NULL ;   \
    if (Ax != NULL) { mxFree (Ax) ; } Ax = NULL ;   \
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
    GrB_Descriptor desc = NULL ;
    GrB_Matrix A = NULL;
    uint64_t *Ap = NULL, *Aj = NULL ;
    double *Ax = NULL ;

    //--------------------------------------------------------------------------
    // check valid secure matrix and vector pack
    //--------------------------------------------------------------------------

    OK (GrB_Descriptor_new (&desc)) ;
    OK (GrB_Descriptor_set_INT32 (desc, GxB_SECURE_IMPORT, GxB_IMPORT)) ;

    // Controls: valid data, secure pack succeeds and keeps the object
    pack_matrix (0, desc, "Matrix pack_CSR, secure, valid:") ;
    pack_vector (0, desc, "Vector pack_CSC, secure, valid:") ;

    //--------------------------------------------------------------------------
    // try an invalid secure import
    //--------------------------------------------------------------------------

    // construct the problem
    Ap = mxMalloc (3 * sizeof (uint64_t)) ;
    Aj = mxMalloc (2 * sizeof (uint64_t)) ;
    Ax = mxMalloc (2 * sizeof (double)) ;

    Ap[0] = 0 ; Ap[1] = 1 ; Ap[2] = 2 ;
    Aj[0] = 0 ; Aj[1] = 7 ;
    Ax[0] = 1 ; Ax[1] = 2 ;

    // import Ap, Aj, and Ax into A
    info = GxB_Matrix_import_CSR (&A, GrB_FP64, 2, 2, &Ap, &Aj, (void **) &Ax,
        24, 16, 16, false, false, desc) ;
    printf ("%-34s info %5d, arrays %s, A %s\n",
        "Matrix import_CSR, secure, bad:", (int) info,
        (Ap == NULL && Aj == NULL && Ax == NULL) ? "taken" : "kept",
        A == NULL ? "NULL" : "set") ;

    CHECK (info == GrB_INVALID_OBJECT) ;
    CHECK (Ap != NULL) ;
    CHECK (Aj != NULL) ;
    CHECK (Ax != NULL) ;
    CHECK (A == NULL) ;

    //--------------------------------------------------------------------------
    // try invalid secure matrix and vector pack
    //--------------------------------------------------------------------------

    // v10.5.3 and earlier, this would cause a double free of the matrix/vector
    pack_matrix (1, desc, "Matrix pack_CSR, secure, bad:") ;
    pack_vector (1, desc, "Vector pack_CSC, secure, bad:") ;

    //--------------------------------------------------------------------------
    // free workspace and finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

