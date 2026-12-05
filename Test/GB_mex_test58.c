//------------------------------------------------------------------------------
// GB_mex_test58: C<M>+=A*B when C is full with A, B with zero inner dimension
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier, an accumulated product into a full C over
// an inner dimension of 0 fails with GrB_DIMENSION_MISMATCH: "C(Rows,Cols) is
// 3-by-1 / input is 0-by-0".
//
// In that version: C<M> += A*B, with C full, accum equal to the semiring's
// monoid and no C_replace, lets GB_AxB_meta compute C in place
// (can_do_in_place).  The dot method then tries dot4, which takes no mask
// (and, for some types, has no kernel when the JIT is off), and falls through
// to its "empty dot" case for A->vlen == 0 (GB_AxB_dot.c): with C_in given, it
// returns GrB_SUCCESS at once, without setting *done_in_place and without
// building C.  GB_mxm then applies the accum and the mask to that C, an empty
// header that is 0-by-0, and GB_subassign rejects its dimensions.
// GrB_Matrix_reduce_Monoid to a vector is an mxv, so it fails the same way.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

static int burble = 0 ;

//------------------------------------------------------------------------------
// out_vector: construct a test vector
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Vector_free (&w) ;                          \
}

// a vector of size n, every entry 1 (full), or entries 0 and 2 only (sparse)
static GrB_Vector out_vector (GrB_Type type, GrB_Index n, int full)
{
    GrB_Info info ;
    GrB_Vector w = NULL ;
    OK (GrB_Vector_new (&w, type, n)) ;
    if (full)
    {
        OK (GrB_Vector_assign_INT32 (w, NULL, NULL, 1, GrB_ALL, n, NULL)) ;
    }
    else
    {
        OK (GrB_Vector_setElement_INT32 (w, 1, 0)) ;
        OK (GrB_Vector_setElement_INT32 (w, 1, 2)) ;
    }
    OK (GrB_Vector_wait (w, GrB_MATERIALIZE)) ;
    return (w) ;
}

//------------------------------------------------------------------------------
// sparsity: return a string describing the sparsity of a vector
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

static const char *sparsity (GrB_Vector w)
{
    GrB_Info info ;
    int32_t s ;
    OK (GrB_Vector_get_INT32 (w, &s, GxB_SPARSITY_STATUS)) ;
    return (s == GxB_FULL) ? "full" : (s == GxB_BITMAP) ? "bitmap" :
        (s == GxB_SPARSE) ? "sparse" : "hypersparse" ;
}

//------------------------------------------------------------------------------
//check: ensures that w still holds what out_vector gave it
//------------------------------------------------------------------------------

static void check (const char *what, GrB_Info info, GrB_Vector w, int full)
{
    GrB_Index nvals ;
    double sum = 0 ;
    if (info != GrB_SUCCESS)
    {
        const char *err = NULL ;
        GrB_Vector_error (&err, w) ;
        printf ("BUG: %-52s returned %d (%s)\n", what, (int) info,
            (info == GrB_DIMENSION_MISMATCH) ? "GrB_DIMENSION_MISMATCH" : "?") ;
        if (err != NULL && err [0] != '\0') printf ("     %s\n", err) ;
        CHECK (false) ;
        return ;
    }
    OK (GrB_Vector_nvals (&nvals, w)) ;
    OK (GrB_Vector_reduce_FP64 (&sum, NULL, GrB_PLUS_MONOID_FP64, w, NULL)) ;
    GrB_Index expected = full ? 3 : 2 ;
    if (nvals != expected || sum != (double) expected)
    {
        printf ("BUG: %-52s changed C: nvals %d, sum %g (expected %d, %d)\n",
            what, (int) nvals, sum, (int) expected, (int) expected) ;
        CHECK (false) ;
    }
    else
    {
        printf ("ok:  %-52s C unchanged\n", what) ;
    }
}

//------------------------------------------------------------------------------
// mxv_case: w<mask> += A*v, A n-by-k and v of size k, both empty, over type t
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Vector_free (&w) ;                          \
    GrB_Vector_free (&m) ;                          \
    GrB_Vector_free (&v) ;                          \
    GrB_Matrix_free (&A) ;                          \
}

static void mxv_case (const char *what, GrB_Type t, GrB_BinaryOp accum,
    GrB_Semiring semiring, GrB_Index k, int full, int masked,
    GrB_Descriptor desc)
{
    GrB_Info info ;
    GrB_Vector w = NULL, m = NULL, v = NULL ;
    GrB_Matrix A = NULL ;

    w = out_vector (t, 3, full) ;
    OK (GrB_Vector_new (&m, GrB_BOOL, 3)) ;
    OK (GrB_Vector_setElement_BOOL (m, true, 0)) ;
    OK (GrB_Vector_setElement_BOOL (m, true, 1)) ;
    OK (GrB_Vector_wait (m, GrB_MATERIALIZE)) ;
    OK (GrB_Matrix_new (&A, t, 3, k)) ;
    OK (GrB_Vector_new (&v, t, k)) ;
    char label [128] ;
    snprintf (label, sizeof (label), "%s, C %s", what, sparsity (w)) ;
    if (burble)
    {
        OK (GrB_set (GrB_GLOBAL, true, GxB_BURBLE)) ;
    }
    info = GrB_mxv (w, masked ? m : NULL, accum, semiring, A, v, desc);
    if (burble)
    {
        OK (GrB_set (GrB_GLOBAL, false, GxB_BURBLE)) ; printf ("\n") ;
    }
    check (label, info, w, full) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// reduce_case: w<m> += sum (A, 2), A 3-by-0
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                    \
{                                                   \
    GrB_Vector_free (&w) ;                          \
    GrB_Vector_free (&m) ;                          \
    GrB_Matrix_free (&A) ;                          \
}

static void reduce_case (void)
{
    GrB_Info info ;
    GrB_Vector w = NULL, m = NULL ;
    GrB_Matrix A = NULL ;

    w = out_vector (GrB_INT32, 3, 1) ;
    OK (GrB_Vector_new (&m, GrB_BOOL, 3)) ;
    OK (GrB_Vector_setElement_BOOL (m, true, 0)) ;
    OK (GrB_Vector_setElement_BOOL (m, true, 1)) ;
    OK (GrB_Matrix_new (&A, GrB_INT32, 3, 0)) ;
    if (burble)
    {
        OK (GrB_set (GrB_GLOBAL, true, GxB_BURBLE)) ;
    }
    info = GrB_Matrix_reduce_Monoid (w, m, GrB_PLUS_INT32,
        GrB_PLUS_MONOID_INT32, A, GrB_DESC_S) ;
    if (burble)
    {
        OK (GrB_set (GrB_GLOBAL, false, GxB_BURBLE)) ; printf ("\n") ;
    }
    check ("w<m> += sum (A 3x0, rowwise), INT32, C full", info, w, 1) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test58 mexFunction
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

    OK (GrB_set (GrB_GLOBAL, (int32_t) GxB_JIT_OFF, GxB_JIT_C_CONTROL)) ;

    int32_t ver [3] ;
    OK (GrB_get (GrB_GLOBAL, ver, GrB_LIBRARY_VER_MAJOR)) ;
    OK (GrB_get (GrB_GLOBAL, ver + 1, GrB_LIBRARY_VER_MINOR)) ;
    OK (GrB_get (GrB_GLOBAL, ver + 2, GrB_LIBRARY_VER_PATCH)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d, JIT off\n\n", ver [0], ver [1],
        ver [2]) ;

    // the bug in v10.5.3: an inner dimension of 0 with C full
    mxv_case ("w<m> += A*v, A 3x0, INT32, mask structural", GrB_INT32,
        GrB_PLUS_INT32, GrB_PLUS_TIMES_SEMIRING_INT32, 0, 1, 1, GrB_DESC_S) ;
    mxv_case ("w<!m> += A*v, A 3x0, INT32, mask complemented", GrB_INT32,
        GrB_PLUS_INT32, GrB_PLUS_TIMES_SEMIRING_INT32, 0, 1, 1, GrB_DESC_SC) ;
    mxv_case ("w<m> += A*v, A 3x0, FP64, mask valued", GrB_FP64,
        GrB_PLUS_FP64, GrB_PLUS_TIMES_SEMIRING_FP64, 0, 1, 1, NULL) ;
    mxv_case ("w += A*v, A 3x0, UINT8, no mask", GrB_UINT8,
        GrB_PLUS_UINT8, GrB_PLUS_TIMES_SEMIRING_UINT8, 0, 1, 0, NULL) ;
    reduce_case ( ) ;

    // controls: the same calls with an inner dimension of 1, with C sparse,
    // and unmasked INT32 (dot4 has a kernel for it)
    printf ("\ncontrols:\n") ;
    mxv_case ("w<m> += A*v, A 3x1 empty, INT32, mask structural", GrB_INT32,
        GrB_PLUS_INT32, GrB_PLUS_TIMES_SEMIRING_INT32, 1, 1, 1, GrB_DESC_S) ;
    mxv_case ("w<m> += A*v, A 3x0, INT32, mask structural", GrB_INT32,
        GrB_PLUS_INT32, GrB_PLUS_TIMES_SEMIRING_INT32, 0, 0, 1, GrB_DESC_S) ;
    mxv_case ("w += A*v, A 3x0, INT32, no mask", GrB_INT32,
        GrB_PLUS_INT32, GrB_PLUS_TIMES_SEMIRING_INT32, 0, 1, 0, NULL) ;

    //--------------------------------------------------------------------------
    // free workspace and finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

