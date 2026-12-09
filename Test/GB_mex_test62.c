//------------------------------------------------------------------------------
// GB_mex_test62: check for bug fix to GrB_build when JIT fails
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS 9.4.0 to 10.5.3, a build that typecasts reports success with
// wrong values when its JIT kernel fails to compile or load.
//
// GB_builder assembles tuples with a typecast through the JIT kernel, or the
// generic kernel if the JIT returns GrB_NO_VALUE.  Then it sets info to
// GrB_SUCCESS whatever the JIT returned, so a GxB_JIT_ERROR (or out of memory)
// is lost and the values are never written: T->x is left as it was allocated.
// Since 9.4.0, a JIT kernel that fails to compile returns GxB_JIT_ERROR
// (before, it returned GrB_NO_VALUE and the generic kernel ran), so any JIT
// failure now gets here: no working compiler, a cache folder it cannot write,
// or another process racing on the same cache folder.
//
// This MRE gives the JIT a compiler that does not exist, turns it "on", and
// builds an INT64 matrix from double values two ways:
//   1. GrB_Matrix_build_FP64 into an INT64 matrix;
//   2. GrB_Matrix_setElement_FP64 on new entries of an INT64 matrix, which
//      leaves pending tuples of type FP64, and then GrB_Matrix_nvals, whose
//      GB_wait assembles them with GB_builder.
// Both return GrB_SUCCESS, and the values are wrong (0 in our runs).
//
// The cache folder is a new mre_cache_XXXXXX in the current directory,
// removed at the end, so no kernel compiled earlier can hide the bug.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"
#include <unistd.h>

#undef I     // from complex.h

static int burble = false ;

#undef  FREE_ALL
#define FREE_ALL ;

//------------------------------------------------------------------------------
// control: get the JIT control setting
//------------------------------------------------------------------------------

static int control (void)
{
    int32_t c = -1 ;
    GxB_Global_Option_get_INT32 (GxB_JIT_C_CONTROL, &c) ;
    return ((int) c) ;
}

//------------------------------------------------------------------------------
// check: check the result
//------------------------------------------------------------------------------

// after a succesfull call that returned got_info, A should hold A(i,i) =
// want [i] for i = 0..3 and nothing else

static void check (const char *what, GrB_Info got_info, GrB_Matrix A,
    const int64_t want [4])
{
    GrB_Info info ;
    int c = control ( ) ;
    OK (GxB_Global_Option_set_INT32 (GxB_JIT_C_CONTROL, GxB_JIT_OFF)) ;
    if (got_info != GrB_SUCCESS)
    {
        printf ("ok:   %s\n      returned %d (an error), JIT control %d\n",
            what, (int) got_info, c) ;
    }
    else
    {
        GrB_Info valid = GxB_Matrix_fprint (A, "A", GxB_SILENT, NULL) ;
        GrB_Index n = 0, I [16], J [16] ;
        int64_t X [16] ;
        char got [512] = "" ;
        int wrong = (valid != GrB_SUCCESS) ;

        if (!wrong)
        {
            OK (GrB_Matrix_nvals (&n, A)) ;
            GrB_Index n2 = 16 ;
            if (n <= 16)
            {
                OK (GrB_Matrix_extractTuples_INT64 (I, J, X, &n2, A)) ;
            }
            int wrong = (n != 4) ;
            for (GrB_Index k = 0 ; k < n && k < 16 ; k++)
            {
                char e [64] ;
                snprintf (e, sizeof (e), " (%llu,%llu)=%lld",
                    (unsigned long long) I [k], (unsigned long long) J [k],
                    (long long) X [k]) ;
                strcat (got, e) ;
                wrong += (k >= 4 || (I [k] != k) || (J [k] != k)
                    || (X [k] != want [k])) ;
            }
        }

        printf ("%s %s\n      returned GrB_SUCCESS, JIT control %d\n",
            wrong ? "BUG: " : "ok:  ", what, c) ;
        printf ("      got      nvals %llu:%s\n", (unsigned long long) n, got) ;
        printf ("      expected nvals 4: (0,0)=%lld (1,1)=%lld (2,2)=%lld"
            " (3,3)=%lld\n", (long long) want [0], (long long) want [1],
            (long long) want [2], (long long) want [3]) ;
        CHECK (wrong == 0) ;
    }
    OK (GxB_Global_Option_set_INT32 (GxB_JIT_C_CONTROL, GxB_JIT_ON)) ;
}

//------------------------------------------------------------------------------
// GB_mex_test62 mexFunction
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
    GrB_Matrix A = NULL ;

    bool malloc_debug = GB_mx_get_global (true) ;

    // all settings are reset at the end by calling GB_mx_at_exit
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, burble, GxB_BURBLE)) ;

    printf ("SuiteSparse:GraphBLAS %d.%d.%d (header)\n",
        GxB_IMPLEMENTATION_MAJOR, GxB_IMPLEMENTATION_MINOR,
        GxB_IMPLEMENTATION_SUB) ;

    // get fallback
    int fallback = 0 ;
    if (nargin > 0)
    {
        fallback = (int) mxGetScalar (pargin [0]) ;
    }
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, fallback, GxB_JIT_ERROR_FALLBACK)) ;
    printf ("error fallback: %d\n", fallback) ;

    //--------------------------------------------------------------------------
    // run the tests
    //--------------------------------------------------------------------------

    for (int trial = 0 ; trial <= 1 ; trial++)
    {

        //----------------------------------------------------------------------
        // create the JIT cache
        //----------------------------------------------------------------------

        printf ("------------- trial %d: ", trial) ;
        char cache [] = "mre_cache_XXXXXX" ;
        if (mkdtemp (cache) == NULL)
        {
            perror ("mkdtemp") ;
            CHECK (0) ;
        }
        char path [4096] ;
        if (getcwd (path, sizeof (path) - 32) == NULL)
        {
            CHECK (0) ;
        }
        strcat (path, "/") ;
        strcat (path, cache) ;
        printf ("JIT cache %s:\n", path) ;
        OK (GxB_Global_Option_set_CHAR (GxB_JIT_CACHE_PATH, path)) ;

        //----------------------------------------------------------------------
        // trial 0: use the default compiler.  trial 1: use a nonexistent one
        //----------------------------------------------------------------------

        if (trial == 0)
        {
            // all the tests below should succeed in building the matrix
            printf ("with valid compiler\n") ;
        }
        else
        {
            // a compiler that does not exist: every JIT kernel fails to compile
            printf ("with invalid compiler (jit errors expected below)\n") ;
            OK (GxB_Global_Option_set_CHAR (GxB_JIT_C_COMPILER_NAME,
                "/nonexistent/cc")) ;
        }
        OK (GxB_Global_Option_set_INT32 (GxB_JIT_C_CONTROL, GxB_JIT_ON)) ;

        //----------------------------------------------------------------------
        // 1. build an INT64 matrix from double values, with dup PLUS
        //----------------------------------------------------------------------

        GrB_Index I [5] = { 0, 1, 2, 3, 3 } ;
        double X [5] = { 1, 2, 3, 4, 5 } ;
        const int64_t want1 [4] = { 1, 2, 3, 9 } ;
        OK (GrB_Matrix_new (&A, GrB_INT64, 4, 4)) ;
        info = GrB_Matrix_build_FP64 (A, I, I, X, 5, GrB_PLUS_INT64) ;
        printf ("build, trial: %d, info: %d\n", trial, info) ;
        check ("GrB_Matrix_build_FP64 into an INT64 matrix", info, A, want1) ;
        GrB_Matrix_free (&A) ;
        if (trial == 0 || fallback == 1)
        {
            CHECK (info == GrB_SUCCESS) ;
        }
        else
        {
            CHECK (info == GxB_JIT_ERROR) ;
        }

        //----------------------------------------------------------------------
        // 2. pending tuples of type FP64 in an INT64 matrix
        //----------------------------------------------------------------------

        // Build the first two entries with the JIT off, then add two new
        // entries with setElement_FP64, and let GrB_Matrix_nvals assemble
        // them.  A is large so it stays sparse (a small A is bitmap, and has
        // no pending tuples).

        const int64_t want2 [4] = { 1, 2, 7, 8 } ;
        int64_t X2 [2] = { 1, 2 } ;
        OK (GxB_Global_Option_set_INT32 (GxB_JIT_C_CONTROL, GxB_JIT_OFF)) ;
        OK (GrB_Matrix_new (&A, GrB_INT64, 1000, 1000)) ;     // large: sparse
        OK (GrB_Matrix_build_INT64 (A, I, I, X2, 2, GrB_PLUS_INT64)) ;
        OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
        OK (GxB_Global_Option_set_INT32 (GxB_JIT_C_CONTROL, GxB_JIT_ON)) ;
        OK (GrB_Matrix_setElement_FP64 (A, 7.0, 2, 2)) ;
        OK (GrB_Matrix_setElement_FP64 (A, 8.0, 3, 3)) ;
        GrB_Index nvals = 0 ;
        info = GrB_Matrix_nvals (&nvals, A) ;
        check ("setElement_FP64 into INT64, then nvals", info, A, want2) ;
        printf ("setEl, trial: %d, info: %d\n", trial, info) ;
        if (trial == 0 || fallback == 1)
        {
            CHECK (info == GrB_SUCCESS) ;
        }
        else
        {
            CHECK (info == GxB_JIT_ERROR) ;
        }

        //----------------------------------------------------------------------
        // delete the cache folder and free everthing
        //----------------------------------------------------------------------

        char cmd [4200] ;
        snprintf (cmd, sizeof (cmd), "rm -rf '%s'", path) ;
        printf ("cmd [%s]\n", cmd) ;
        if (system (cmd) != 0) { }
        FREE_ALL ;
    }

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    // many settings have been revised, so remove them by calling GrB_finalize.
    // The next test will re-init GraphBLAS with all default settings.
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test62:  all tests passed\n\n") ;
    GB_mx_at_exit ( ) ;
}

