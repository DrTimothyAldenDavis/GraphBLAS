//------------------------------------------------------------------------------
// GB_mex_test71: test vector load
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3, GxB_Vector_load accepts an n whose size in bytes
// overflows, so a tiny X becomes a vector of 2^60 or more entries.
//
// GxB_Vector_load checks X_memsize < n * type->size with no overflow check,
// and does not check n against GB_NMAX (2^60), the largest valid vector
// length.  When n * type->size wraps past 2^64, a small X passes, and V gets
// length n with X as its values.  Reads of V(i) then run past the end of X.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"

//------------------------------------------------------------------------------
// read_entry: read V(i) and report what happened
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL ;

static void read_entry (GrB_Vector V, GrB_Type type, uint64_t i,
    const char *what)
{
    GrB_Info info ;
    float xf = 0 ;
    GxB_FC64_t xz = GxB_CMPLX (0, 0) ;
    GrB_Info info2 = (type == GrB_FP32) ?
        GrB_Vector_extractElement_FP32 (&xf, V, i) :
        GxB_Vector_extractElement_FC64 (&xz, V, i) ;
    printf ("    V(%s): info %d, value %g\n", what, (int) info2,
        (type == GrB_FP32) ? (double) xf : creal (xz)) ;
    OK (info2) ;
}

//------------------------------------------------------------------------------
// load: load n entries of the given type from an X of X_memsize bytes
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                \
{                                               \
    GrB_Vector_free (&V) ;                      \
    if (X != NULL) { free (X) ; } ; X = NULL ;  \
}

static bool load (const char *what, GrB_Type type, uint64_t n,
    uint64_t X_memsize, bool too_small)
{
    GrB_Info info ;
    GrB_Vector V = NULL ;
    void *X = NULL ;

    OK (GrB_Vector_new (&V, type, 0)) ;
    X = calloc (1, X_memsize) ;
    int arena = 0 ;

    info = GxB_Vector_load (V, &X, type, n, X_memsize,
        GrB_DEFAULT + arena, NULL) ;

    bool bug = false ;
    if (info == GrB_SUCCESS)
    {
        uint64_t size ;
        OK (GrB_Vector_size (&size, V)) ;
        bug = too_small ;
        printf ("%s %s: loaded, length %llu\n", bug ? "BUG:" : "ok: ", what,
            (unsigned long long) size) ;
        if (bug)
        {
            read_entry (V, type, 1000, "1000") ;
            read_entry (V, type, ((uint64_t) 1) << 40, "2^40") ;
        }
    }
    else if (info == GrB_INVALID_VALUE)
    {
        bug = !too_small ;
        printf ("%s %s: rejected (GrB_INVALID_VALUE)\n", bug ? "FAIL:" :
            "ok: ", what) ;
    }
    else
    {
        printf ("FAIL: %s returned %d\n", what, (int) info) ;
        bug = true ;
    }

    FREE_ALL ;
    return (bug) ;
}

//------------------------------------------------------------------------------
// GB_mex_test71 mexFunction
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

    int ver [3] ;
    OK (GxB_get (GxB_LIBRARY_VERSION, ver)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d\n", ver [0], ver [1], ver [2]) ;
    const uint64_t two60 = ((uint64_t) 1) << 60 ;
    const uint64_t two62 = ((uint64_t) 1) << 62 ;
    int bugs = 0 ;

    //--------------------------------------------------------------------------
    // run the tests
    //--------------------------------------------------------------------------

    // 2^62+2 FP32 entries need 2^64+8 bytes, which wraps to 8
    bugs += load ("n = 2^62+2 FP32, X 8 bytes ", GrB_FP32, two62 + 2, 8,
        true) ;
    // n = 2^60 is a valid length, but 2^60 FC64 entries need 2^64 bytes,
    // which wraps to 0
    bugs += load ("n = 2^60 FC64,   X 16 bytes", GxB_FC64, two60, 16, true) ;
    // controls: too small without overflow, and exactly right
    bugs += load ("n = 3 FP64,      X 16 bytes", GrB_FP64, 3, 16, true) ;
    bugs += load ("n = 2 FP64,      X 16 bytes", GrB_FP64, 2, 16, false) ;

    if (bugs > 0)
    {
        printf ("BUG: %d load(s) accepted an X too small for n entries\n",
            bugs) ;
    }
    else
    {
        printf ("OK: every X too small for n entries was rejected\n") ;
    }

    CHECK (bugs == 0) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

