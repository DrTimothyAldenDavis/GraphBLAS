//------------------------------------------------------------------------------
// GB_mex_test66: GrB_mxm and related: C iso with empty inner dimension
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// mxm, mxv, vxm and reduce-to-vector return entries when both operands are
// iso and the inner dimension (or the reduced dimension) is 0.
//
// C(i,j) exists only if some k has both A(i,k) and B(k,j).  With an inner
// dimension of 0 there is no k, so C has no entries.  But an iso matrix with a
// dimension of 0 is "as-if-full" (it holds all of its 0 positions), and (in
// GraphBLAS 10.5.3 and earlier) GB_AxB_saxpy and GB_AxB_dot take their "iso
// full" shortcut whenever A and B are both iso and as-if-full: they return C
// as an iso full m-by-n matrix, whose value is GB_AxB_iso's reduction of n = 0
// copies of a*b, which GB_reduce_worker_iso returns as a*b itself.
// Reduce-to-vector is an mxv with an iso full vector, so an iso m-by-0 matrix
// reduced rowwise gets m entries.  With accum, C += A*B adds a*b to every
// entry of C.
//
// Iso operands with a 0 dimension come from GxB_Matrix_build_Scalar with no
// tuples, or from extracting an empty region of any iso matrix, X(:,[]).
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

static GrB_Index nothing [1] = { 0 } ;

//------------------------------------------------------------------------------
// iso_matrix: construct an iso-valued matrix
//------------------------------------------------------------------------------

// An iso m-by-n matrix with value x and no entries, where m or n is 0: the
// empty region Y(:,[]) or Y([],:) of an iso matrix Y with two entries.

#undef  FREE_WORKSPACE
#define FREE_WORKSPACE                  \
{                                       \
    GrB_Matrix_free (&Y) ;              \
    GrB_Scalar_free (&s) ;              \
}

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    FREE_WORKSPACE ;                    \
    GrB_Matrix_free (&A) ;              \
}

static GrB_Matrix iso_matrix (GrB_Index m, GrB_Index n, double x)
{
    GrB_Info info ;
    GrB_Matrix Y = NULL, A = NULL ;
    GrB_Scalar s = NULL ;

    GrB_Index Yi [2] = { 0, 1 } ;
    OK (GrB_Scalar_new (&s, GrB_FP64)) ;
    OK (GrB_Scalar_setElement_FP64 (s, x)) ;
    OK (GrB_Matrix_new (&Y, GrB_FP64, m ? m : 6, n ? n : 6)) ;
    OK (GxB_Matrix_build_Scalar (Y, Yi, Yi, s, 2)) ;
    OK (GrB_Matrix_new (&A, GrB_FP64, m, n)) ;
    OK (GrB_Matrix_extract (A, NULL, NULL, Y, m ? GrB_ALL : nothing, m,
        n ? GrB_ALL : nothing, n, NULL)) ;
    OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;

    FREE_WORKSPACE ;
    return (A) ;
}

//------------------------------------------------------------------------------
// iso_build: construct an iso-valued matrix with build
//------------------------------------------------------------------------------

#undef  FREE_WORKSPACE
#define FREE_WORKSPACE                  \
{                                       \
    GrB_Scalar_free (&s) ;              \
}

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    FREE_WORKSPACE ;                    \
    GrB_Matrix_free (&A) ;              \
}

// An iso m-by-n matrix built from no tuples: GxB_Matrix_build_Scalar makes it
// iso, but stores no value, so its iso value is 0.
static GrB_Matrix iso_build (GrB_Index m, GrB_Index n, double x)
{
    GrB_Info info ;
    GrB_Matrix A = NULL ;
    GrB_Scalar s = NULL ;

    OK (GrB_Scalar_new (&s, GrB_FP64)) ;
    OK (GrB_Scalar_setElement_FP64 (s, x)) ;
    OK (GrB_Matrix_new (&A, GrB_FP64, m, n)) ;
    OK (GxB_Matrix_build_Scalar (A, nothing, nothing, s, 0)) ;
    OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
    FREE_WORKSPACE ;
    return (A) ;
}

//------------------------------------------------------------------------------
// iso_vector: construct an iso-valued vector
//------------------------------------------------------------------------------

#undef  FREE_WORKSPACE
#define FREE_WORKSPACE                  \
{                                       \
    GrB_Vector_free (&y) ;              \
    GrB_Scalar_free (&s) ;              \
}

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    FREE_WORKSPACE ;                    \
    GrB_Vector_free (&v) ;              \
}

// an iso vector of size 0 with value x: the empty region y([]) of an iso y
static GrB_Vector iso_vector (double x)
{
    GrB_Info info ;
    GrB_Vector y = NULL, v = NULL ;
    GrB_Scalar s = NULL ;

    GrB_Index yi [2] = { 0, 1 } ;
    OK (GrB_Scalar_new (&s, GrB_FP64)) ;
    OK (GrB_Scalar_setElement_FP64 (s, x)) ;
    OK (GrB_Vector_new (&y, GrB_FP64, 6)) ;
    OK (GxB_Vector_build_Scalar (y, yi, s, 2)) ;
    OK (GrB_Vector_new (&v, GrB_FP64, 0)) ;
    OK (GrB_Vector_extract (v, NULL, NULL, y, nothing, 0, NULL)) ;
    OK (GrB_Vector_wait (v, GrB_MATERIALIZE)) ;
    FREE_WORKSPACE ;
    return (v) ;
}

//------------------------------------------------------------------------------
// describe: print a description of a matrix
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

static void describe (const char *name, GrB_Matrix A)
{
    GrB_Info info ;
    GrB_Index m, n ;
    bool iso ;
    int sparsity ;
    OK (GrB_Matrix_nrows (&m, A)) ;
    OK (GrB_Matrix_ncols (&n, A)) ;
    OK (GxB_Matrix_iso (&iso, A)) ;
    OK (GxB_Matrix_Option_get (A, GxB_SPARSITY_STATUS, &sparsity)) ;
    printf ("  %s: %d-by-%d, %s, %s\n", name, (int) m, (int) n,
        iso ? "iso" : "non-iso",
        sparsity == GxB_FULL ? "full" : sparsity == GxB_BITMAP ? "bitmap" :
        sparsity == GxB_SPARSE ? "sparse" : "hypersparse") ;
}

//------------------------------------------------------------------------------
// check: check the result
//------------------------------------------------------------------------------

static void check (const char *what, GrB_Index nvals, double x,
    GrB_Index expected)
{
    GrB_Info info ;
    bool right = (nvals == expected) ;
    printf ("%s %-50s nvals %2d", right ? "ok: " : "BUG:", what, (int) nvals) ;
    if (nvals > 0) printf (", first value %g", x) ;
    if (!right) printf (" (expected %d)", (int) expected) ;
    printf ("\n") ;
    CHECK (right) ;
}

//------------------------------------------------------------------------------
// check_matrix: check a matrix
//------------------------------------------------------------------------------

static void check_matrix (const char *what, GrB_Matrix C, GrB_Index expected)
{
    GrB_Info info ;
    GrB_Index nvals ;
    double x = 0 ;
    OK (GrB_Matrix_nvals (&nvals, C)) ;
    if (nvals > 0) OK (GrB_Matrix_extractElement_FP64 (&x, C, 0, 0)) ;
    check (what, nvals, x, expected) ;
}

//------------------------------------------------------------------------------
// check_vector: check a vector
//------------------------------------------------------------------------------

static void check_vector (const char *what, GrB_Vector w, GrB_Index expected)
{
    GrB_Info info ;
    GrB_Index nvals ;
    double x = 0 ;
    OK (GrB_Vector_nvals (&nvals, w)) ;
    if (nvals > 0) OK (GrB_Vector_extractElement_FP64 (&x, w, 0)) ;
    check (what, nvals, x, expected) ;
}

//------------------------------------------------------------------------------
// mxm: C = A*B into a new 2-by-3 C, with the given semiring and AxB method
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&C) ;              \
    GrB_Descriptor_free (&desc) ;       \
}

static void mxm (const char *what, GrB_Matrix A, GrB_Matrix B,
    GrB_Semiring semiring, int method)
{
    GrB_Info info ;
    GrB_Matrix C = NULL ;
    GrB_Descriptor desc = NULL ;

    OK (GrB_Matrix_new (&C, GrB_FP64, 2, 3)) ;
    OK (GrB_Descriptor_new (&desc)) ;
    OK (GrB_Descriptor_set (desc, GxB_AxB_METHOD, method)) ;
    OK (GrB_mxm (C, NULL, NULL, semiring, A, B, desc)) ;
    check_matrix (what, C, 0) ;
    FREE_ALL ;
}

//------------------------------------------------------------------------------
// GB_mex_test66 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&B) ;              \
    GrB_Matrix_free (&A4) ;             \
    GrB_Matrix_free (&A0) ;             \
    GrB_Matrix_free (&N) ;              \
    GrB_Matrix_free (&N4) ;             \
    GrB_Matrix_free (&C) ;              \
    GrB_Vector_free (&v) ;              \
    GrB_Vector_free (&w) ;              \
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
    GrB_Matrix A = NULL, B = NULL, A4 = NULL, A0 = NULL, N = NULL, N4 = NULL,
        C = NULL ;
    GrB_Vector v = NULL, w = NULL ;
    bool burble = false ;

    int ver [3] ;
    OK (GxB_get (GxB_LIBRARY_VERSION, ver)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d\n", ver [0], ver [1], ver [2]) ;

    //--------------------------------------------------------------------------
    // construct test matrices and vectors
    //--------------------------------------------------------------------------

    A = iso_matrix (2, 0, 2) ;   // iso 2-by-0, value 2
    B = iso_matrix (0, 3, 3) ;   // iso 0-by-3, value 3
    A4 = iso_matrix (4, 0, 2) ;  // iso 4-by-0, value 2
    A0 = iso_build (0, 4, 2) ;   // iso 0-by-4, from no tuples
    v = iso_vector (5) ;         // iso, size 0, value 5
    OK (GrB_Matrix_new (&N, GrB_FP64, 2, 0)) ;      // non-iso 2-by-0
    OK (GrB_Matrix_new (&N4, GrB_FP64, 4, 0)) ;     // non-iso 4-by-0

    printf ("operands:\n") ;
    describe ("A  = Y(:,[]), Y iso 2-by-6, value 2", A) ;
    describe ("B  = Y([],:), Y iso 6-by-3, value 3", B) ;
    describe ("A4 = Y(:,[]), Y iso 4-by-6, value 2", A4) ;
    describe ("v  = y([]), y iso of size 6, value 5", (GrB_Matrix) v) ;
    describe ("A0 = build_Scalar (0-by-4, no tuples)", A0) ;
    describe ("N  = GrB_Matrix_new (2-by-0), control", N) ;

    int burb ;
    OK (GrB_Global_get_INT32 (GrB_GLOBAL, &burb, GxB_BURBLE)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burble, GxB_BURBLE)) ;

    //--------------------------------------------------------------------------
    // test C = A*B, 2-by-0 times 0-by-3
    //--------------------------------------------------------------------------

    mxm ("C = A*B, plus_times, default method", A, B,
        GrB_PLUS_TIMES_SEMIRING_FP64, GxB_DEFAULT) ;
    mxm ("C = A*B, plus_times, dot", A, B,
        GrB_PLUS_TIMES_SEMIRING_FP64, GxB_AxB_DOT) ;
    mxm ("C = A*B, plus_times, saxpy", A, B,
        GrB_PLUS_TIMES_SEMIRING_FP64, GxB_AxB_SAXPY) ;
    mxm ("C = A*B, min_plus, default method", A, B,
        GrB_MIN_PLUS_SEMIRING_FP64, GxB_DEFAULT) ;
    mxm ("C = N*B, plus_times, N non-iso (control)", N, B,
        GrB_PLUS_TIMES_SEMIRING_FP64, GxB_DEFAULT) ;

    //--------------------------------------------------------------------------
    // test C += A*B, with C non-iso full: C must not change
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&C, GrB_FP64, 2, 3)) ;
    for (int i = 0 ; i < 2 ; i++)
    {
        for (int j = 0 ; j < 3 ; j++)
        {
            OK (GrB_Matrix_setElement_FP64 (C, 10 + 3*i + j, i, j)) ;
        }
    }
    OK (GrB_mxm (C, NULL, GrB_PLUS_FP64, GrB_PLUS_TIMES_SEMIRING_FP64, A, B,
        NULL)) ;
    double c00 ;
    OK (GrB_Matrix_extractElement_FP64 (&c00, C, 0, 0)) ;
    bool right = (c00 == 10) ;
    printf ("%s %-50s C(0,0) %g%s\n", right ? "ok: " : "BUG:",
        "C += A*B, C full with C(0,0) = 10", c00,
        right ? "" : " (expected 10)") ;
    CHECK (right) ;
    GrB_Matrix_free (&C) ;

    //--------------------------------------------------------------------------
    // test w = A*v and w = v'*B
    //--------------------------------------------------------------------------

    OK (GrB_Vector_new (&w, GrB_FP64, 2)) ;
    OK (GrB_mxv (w, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, A, v, NULL)) ;
    check_vector ("w = A*v, v iso of size 0", w, 0) ;
    GrB_Vector_free (&w) ;
    OK (GrB_Vector_new (&w, GrB_FP64, 3)) ;
    OK (GrB_vxm (w, NULL, NULL, GrB_PLUS_TIMES_SEMIRING_FP64, v, B, NULL)) ;
    check_vector ("w = v'*B, v iso of size 0", w, 0) ;
    GrB_Vector_free (&w) ;

    //--------------------------------------------------------------------------
    // test reduce-to-vector: w(i) = sum (A4 (i,:)), and w(j) = sum (A0 (:,j))
    //--------------------------------------------------------------------------

    OK (GrB_Vector_new (&w, GrB_FP64, 4)) ;
    OK (GrB_Matrix_reduce_Monoid (w, NULL, NULL, GrB_PLUS_MONOID_FP64, A4,
        NULL)) ;
    check_vector ("w = sum (A4, 2), rowwise", w, 0) ;
    OK (GrB_Matrix_reduce_Monoid (w, NULL, NULL, GrB_PLUS_MONOID_FP64, A0,
        GrB_DESC_T0)) ;
    check_vector ("w = sum (A0, 1), columnwise", w, 0) ;
    OK (GrB_Matrix_reduce_Monoid (w, NULL, NULL, GrB_PLUS_MONOID_FP64, N4,
        NULL)) ;
    check_vector ("w = sum (N4, 2), N4 non-iso 4-by-0 (control)", w, 0) ;
    GrB_Vector_free (&w) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burb, GxB_BURBLE)) ;

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

