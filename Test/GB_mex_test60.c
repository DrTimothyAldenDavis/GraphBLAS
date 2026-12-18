//------------------------------------------------------------------------------
// GB_mex_test60: masked assign into an empty matrix/vector
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier: A masked assign into an empty Vector or
// Matrix replaces its sparsity control (and hyper_switch and bitmap_switch)
// with the mask's.
//
// Methods 05e (C<M,struct> = scalar, C empty) and 25 (C<M,struct> = A, C
// empty, A full or bitmap) free C and rebuild it with GB_dup_worker from the
// mask, which copies M's sparsity_control and hyper_switch into C and leaves C
// with the default bitmap_switch.  Each case below sets C's sparsity control
// to bitmap and its bitmap switch (and, for a Matrix, its hyper switch) to
// non-default values, gives the mask a different sparsity control (sparse),
// runs C<M,struct> = 1 or C<M,struct> = A with A full, and checks that C kept
// its settings.  The control cases do the same with a C that already has an
// entry, which takes a different method.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#define N 10
#define C_HYPER  0.25
#define C_BITMAP 0.75

static bool burble = false ;

//------------------------------------------------------------------------------
// sparsity_name: print the sparsity status
//------------------------------------------------------------------------------

static const char *sparsity_name (int32_t s)
{
    switch (s)
    {
        case GxB_HYPERSPARSE : return ("hypersparse") ;
        case GxB_SPARSE      : return ("sparse") ;
        case GxB_BITMAP      : return ("bitmap") ;
        case GxB_FULL        : return ("full") ;
        case GxB_AUTO_SPARSITY : return ("auto") ;
        default              : return ("other") ;
    }
}

//------------------------------------------------------------------------------
// report: check the result
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

// A Vector cannot be hypersparse, and GraphBLAS refuses to set its
// hyper_switch, so a Vector case passes hyper as C_HYPER.

static void report
(
    const char *what,
    int32_t control,
    int32_t status,
    double hyper,
    double bitmap
)
{
    bool kept = (control == GxB_BITMAP && hyper == C_HYPER &&
        bitmap == C_BITMAP) ;
    printf ("%s %-31s control %-6s status %-6s hyper_switch %-6.4g "
        "bitmap_switch %.4g\n", kept ? "ok: " : "BUG:", what,
        sparsity_name (control), sparsity_name (status), hyper, bitmap) ;
    CHECK (kept) ;
}

//------------------------------------------------------------------------------
// vector_case: test the vector case
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                \
{                               \
    GrB_Vector_free (&C) ;      \
    GrB_Vector_free (&M) ;      \
}

static void vector_case (const char *what, bool nonempty, bool full_A)
{
    GrB_Info info ;
    GrB_Vector C = NULL, M = NULL ;

    // construct the C vector
    OK (GrB_Vector_new (&C, GrB_FP64, N)) ;
    OK (GrB_set (C, GxB_BITMAP, GxB_SPARSITY_CONTROL)) ;
    OK (GxB_Vector_Option_set_FP64 (C, GxB_BITMAP_SWITCH, C_BITMAP)) ;
    if (nonempty) OK (GrB_Vector_setElement_FP64 (C, 2, 0)) ;
    OK (GrB_Vector_wait (C, GrB_MATERIALIZE)) ;

    // construct the M vector
    OK (GrB_Vector_new (&M, GrB_BOOL, N)) ;
    OK (GrB_set (M, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Vector_setElement_BOOL (M, true, 1)) ;
    OK (GrB_Vector_setElement_BOOL (M, true, 3)) ;
    OK (GrB_Vector_wait (M, GrB_MATERIALIZE)) ;

    if (full_A)
    {
        // C<M,struct> = A, with A full (Method 25)
        GrB_Vector A ;
        OK (GrB_Vector_new (&A, GrB_FP64, N)) ;
        OK (GrB_Vector_assign_FP64 (A, NULL, NULL, 1, GrB_ALL, N, NULL)) ;
        OK (GrB_Vector_wait (A, GrB_MATERIALIZE)) ;
        OK (GrB_Vector_assign (C, M, NULL, A, GrB_ALL, N, GrB_DESC_S)) ;
        OK (GrB_Vector_free (&A)) ;
    }
    else
    {
        // C<M,struct> = 1 (Method 05e)
        OK (GrB_Vector_assign_FP64 (C, M, NULL, 1, GrB_ALL, N, GrB_DESC_S)) ;
    }
    OK (GrB_Vector_wait (C, GrB_MATERIALIZE)) ;

    // check the result
    int32_t control, status ;
    double hyper, bitmap ;
    OK (GrB_get (C, &control, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_get (C, &status, GxB_SPARSITY_STATUS)) ;
    hyper = C_HYPER ;
    OK (GxB_Vector_Option_get_FP64 (C, GxB_BITMAP_SWITCH, &bitmap)) ;
    report (what, control, status, hyper, bitmap) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// matrix_case: test the vector case
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                \
{                               \
    GrB_Matrix_free (&C) ;      \
    GrB_Matrix_free (&M) ;      \
}

static void matrix_case (const char *what, bool nonempty, bool full_A)
{
    GrB_Info info ;
    GrB_Matrix C = NULL, M = NULL ;

    // Construct the C matrix
    OK (GrB_Matrix_new (&C, GrB_FP64, N, N)) ;
    OK (GrB_set (C, GxB_BITMAP, GxB_SPARSITY_CONTROL)) ;
    OK (GxB_Matrix_Option_set_FP64 (C, GxB_HYPER_SWITCH, C_HYPER)) ;
    OK (GxB_Matrix_Option_set_FP64 (C, GxB_BITMAP_SWITCH, C_BITMAP)) ;
    if (nonempty) OK (GrB_Matrix_setElement_FP64 (C, 2, 0, 0)) ;
    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;

    // Construct the M matrix
    OK (GrB_Matrix_new (&M, GrB_BOOL, N, N)) ;
    OK (GrB_set (M, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Matrix_setElement_BOOL (M, true, 1, 1)) ;
    OK (GrB_Matrix_setElement_BOOL (M, true, 3, 4)) ;
    OK (GrB_Matrix_wait (M, GrB_MATERIALIZE)) ;

    if (full_A)
    {
        // C<M,struct> = A, with A full (Method 25)
        GrB_Matrix A ;
        OK (GrB_Matrix_new (&A, GrB_FP64, N, N)) ;
        OK (GrB_Matrix_assign_FP64 (A, NULL, NULL, 1, GrB_ALL, N, GrB_ALL, N,
            NULL)) ;
        OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
        OK (GrB_Matrix_assign (C, M, NULL, A, GrB_ALL, N, GrB_ALL, N,
            GrB_DESC_S)) ;
        OK (GrB_Matrix_free (&A)) ;
    }
    else
    {
        // C<M,struct> = 1 (Method 05e)
        OK (GrB_Matrix_assign_FP64 (C, M, NULL, 1, GrB_ALL, N, GrB_ALL, N,
            GrB_DESC_S)) ;
    }
    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;

    // check the result
    int32_t control, status ;
    double hyper, bitmap ;
    OK (GrB_get (C, &control, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_get (C, &status, GxB_SPARSITY_STATUS)) ;
    OK (GxB_Matrix_Option_get_FP64 (C, GxB_HYPER_SWITCH, &hyper)) ;
    OK (GxB_Matrix_Option_get_FP64 (C, GxB_BITMAP_SWITCH, &bitmap)) ;
    report (what, control, status, hyper, bitmap) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// empty_mask_case: C<M> += A and C<!M> += A, C bitmap, valued M with no entries
//------------------------------------------------------------------------------

// M->x is NULL for a mask M with no entries, even if M is valued and not
// structural.  An assertion in GB_bitmap_M_scatter_whole did not expect this,
// so this test needs GB_DEBUG to be enabled to trigger that problem.

#undef  FREE_ALL
#define FREE_ALL                \
{                               \
    GrB_Vector_free (&c) ;      \
    GrB_Vector_free (&a) ;      \
    GrB_Matrix_free (&C) ;      \
    GrB_Matrix_free (&M) ;      \
    GrB_Matrix_free (&A) ;      \
}

static void empty_mask_case (bool mask_comp)
{
    GrB_Info info ;
    GrB_Vector c = NULL, a = NULL ;
    GrB_Matrix C = NULL, M = NULL, A = NULL ;

    // C = diag (c) is N-by-N, with C(k,k) = 1 on the diagonal
    OK (GrB_Vector_new (&c, GrB_FP64, N)) ;
    OK (GrB_Vector_assign_FP64 (c, NULL, NULL, 1, GrB_ALL, N, NULL)) ;
    OK (GrB_Matrix_diag (&C, c, 0)) ;
    OK (GrB_set (C, GxB_BITMAP, GxB_SPARSITY_CONTROL)) ;

    // A is N-by-N, with A(k,k+1) = 2 on the first superdiagonal
    OK (GrB_Vector_new (&a, GrB_FP64, N-1)) ;
    OK (GrB_Vector_assign_FP64 (a, NULL, NULL, 2, GrB_ALL, N-1, NULL)) ;
    OK (GrB_Matrix_new (&A, GrB_FP64, N, N)) ;
    OK (GxB_Matrix_diag (A, a, 1, NULL)) ;
    OK (GrB_set (A, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    GrB_Vector_free (&c) ;
    GrB_Vector_free (&a) ;

    // M is N-by-N with no entries
    OK (GrB_Matrix_new (&M, GrB_BOOL, N, N)) ;
    OK (GrB_set (M, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
    OK (GrB_Matrix_wait (C, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_wait (M, GrB_MATERIALIZE)) ;
    CHECK (M->x == NULL) ;

    OK (GrB_Matrix_assign (C, M, GrB_PLUS_FP64, A, GrB_ALL, N, GrB_ALL, N,
        mask_comp ? GrB_DESC_C : NULL)) ;

    GrB_Index nvals ;
    OK (GrB_Matrix_nvals (&nvals, C)) ;
    CHECK (nvals == (mask_comp ? 2*N-1 : N)) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test60 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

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

    int ctrl, burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burble, GxB_BURBLE)) ;

    int ver [3] ;
    OK (GxB_get (GxB_LIBRARY_VERSION, ver)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d\n", ver [0], ver [1], ver [2]) ;
    printf ("C is set to control bitmap, hyper_switch %g, bitmap_switch %g;"
        " M to control sparse\n", C_HYPER, C_BITMAP) ;

    vector_case ("empty Vector, C<M,struct> = 1", false, false) ;
    matrix_case ("empty Matrix, C<M,struct> = 1", false, false) ;
    vector_case ("empty Vector, C<M,struct> = A", false, true) ;
    matrix_case ("empty Matrix, C<M,struct> = A", false, true) ;
    vector_case ("Vector with an entry, = 1", true, false) ;
    matrix_case ("Matrix with an entry, = 1", true, false) ;
    vector_case ("Vector with an entry, = A", true, true) ;
    matrix_case ("Matrix with an entry, = A", true, true) ;

    empty_mask_case (false) ;
    empty_mask_case (true) ;

    //--------------------------------------------------------------------------
    // free workspace and finalize GraphBLAS
    //--------------------------------------------------------------------------

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

