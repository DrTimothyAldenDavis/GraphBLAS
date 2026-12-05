//------------------------------------------------------------------------------
// GB_mex_test68: setting nthreads
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GxB_NTHREADS set to 0 (GrB_DEFAULT) or a negative value gives 1 thread,
// globally and in a GxB_Context. The User Guide says 0 or GrB_DEFAULT means
// the default, omp_get_max_threads ( ).  GxB_CHUNK below 1 does go back to its
// default.
//
// Each setting is read back, and a user-defined unary op applied to a full
// vector of 4M entries counts the threads that run it, to show the setting
// read back is the one used.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include <stdatomic.h>
#include "GB_mex.h"
#include "GB_mex_errors.h"

#define API "GrB_Global_set_INT32 / GxB_Context_set_INT"
#define GLOBAL_SET(v)       GrB_Global_set_INT32 (GrB_GLOBAL, (v), GxB_NTHREADS)
#define GLOBAL_GET(p)       GrB_Global_get_INT32 (GrB_GLOBAL, (p), GxB_NTHREADS)
#define CONTEXT_SET(c, v)   GxB_Context_set_INT ((c), (v), GxB_NTHREADS)
#define CONTEXT_GET(c, p)   GxB_Context_get_INT ((c), (p), GxB_NTHREADS)
#define DEFAULT_NAME "GrB_DEFAULT"
#define DEFAULT_VALUE GrB_DEFAULT

//------------------------------------------------------------------------------
// count_threads: count the threads that run the op
//------------------------------------------------------------------------------

static atomic_int generation, nthreads_seen ;
static _Thread_local int seen_in ;

static void count_threads (void *z, const void *x)
{
    int g = atomic_load_explicit (&generation, memory_order_relaxed) ;
    if (seen_in != g)
    {
        seen_in = g ;
        atomic_fetch_add (&nthreads_seen, 1) ;
    }
    *(double *) z = *(const double *) x ;
}

#define N (1 << 22)
static GrB_Vector v = NULL, w = NULL ;
static GrB_UnaryOp op = NULL ;

//------------------------------------------------------------------------------
// threads_used_desc
//------------------------------------------------------------------------------

static int threads_used_desc (GrB_Descriptor desc)
{
    GrB_Info info ;
    atomic_fetch_add (&generation, 1) ;
    atomic_store (&nthreads_seen, 0) ;
    OK (GrB_Vector_apply (w, NULL, NULL, op, v, desc)) ;
    OK (GrB_Vector_wait (w, GrB_MATERIALIZE)) ;
    return atomic_load (&nthreads_seen) ;
}

#define threads_used() threads_used_desc (NULL)

//------------------------------------------------------------------------------
// GB_mex_test68 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                        \
{                                                       \
    GxB_Context_disengage (ctx) ;                       \
    GxB_Context_free (&ctx) ;                           \
    GrB_UnaryOp_free (&op) ;                            \
    GrB_Vector_free (&v) ;                              \
    GrB_Vector_free (&w) ;                              \
    if (idx != NULL) { mxFree (idx) ; } idx = NULL ;    \
    if (val != NULL) { mxFree (val) ; } val = NULL ;    \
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
    GxB_Context ctx = NULL ;
    GrB_Index *idx = NULL ;
    double *val = NULL ;

    // get the initial nthreads and chunk size 
    int32_t init_nthreads, k ;
    double init_chunk, x ;
    OK (GLOBAL_GET (&init_nthreads)) ;
    OK (GxB_Global_Option_get_FP64 (GxB_CHUNK, &init_chunk)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d (%s): threads: %d, chunk: %g\n",
        GxB_IMPLEMENTATION_MAJOR, GxB_IMPLEMENTATION_MINOR,
        GxB_IMPLEMENTATION_SUB, API, init_nthreads, init_chunk) ;

    OK (GrB_Vector_new (&v, GrB_FP64, N)) ;
    OK (GrB_Vector_new (&w, GrB_FP64, N)) ;

    // distinct values: an iso vector would apply the op once
    idx = mxMalloc (N * sizeof (GrB_Index)) ;
    val = mxMalloc (N * sizeof (double)) ;
    CHECK (idx != NULL && val != NULL) ;
    for (GrB_Index i = 0 ; i < N ; i++)
    {
        idx [i] = i ;
        val [i] = (double) i ;
    }
    OK (GrB_Vector_build_FP64 (v, idx, val, N, GrB_PLUS_FP64)) ;
    OK (GrB_Vector_wait (v, GrB_MATERIALIZE)) ;
    mxFree (idx) ; idx = NULL ;
    mxFree (val) ; val = NULL ;

    OK (GrB_UnaryOp_new (&op, count_threads, GrB_FP64, GrB_FP64)) ;
    printf ("after GrB_init: nthreads %d, chunk %g; the op runs on %d threads\n",
        init_nthreads, init_chunk, threads_used ()) ;

    const int32_t vals [] = {DEFAULT_VALUE, -1} ;
    const char *names [] = {"0 (" DEFAULT_NAME ")", "-1"} ;
    int bad = 0 ;

    printf ("global:\n") ;
    for (int i = 0 ; i < 2 ; i++)
    {
        OK (GLOBAL_SET (4)) ;
        OK (GLOBAL_SET (vals [i])) ;
        OK (GLOBAL_GET (&k)) ;
        int ok = (k == init_nthreads) ;
        printf ("  nthreads 4, then %-15s reads back %2d, the op runs on %2d threads  %s\n",
            names [i], k, threads_used (), ok ? "ok" : "BUG: not the default") ;
        bad |= !ok ;
    }

    for (int i = 0 ; i < 2 ; i++)
    {
        OK (GxB_Global_Option_set_FP64 (GxB_CHUNK, 1000)) ;
        OK (GxB_Global_Option_set_FP64 (GxB_CHUNK, (double) vals [i])) ;
        OK (GxB_Global_Option_get_FP64 (GxB_CHUNK, &x)) ;
        printf ("  chunk 1000, then %-15s reads back %g (control)\n", names [i], x) ;
    }

    OK (GLOBAL_SET (init_nthreads)) ;
    OK (GxB_Global_Option_set_FP64 (GxB_CHUNK, init_chunk)) ;

    OK (GxB_Context_new (&ctx)) ;
    OK (GxB_Context_engage (ctx)) ;
    printf ("GxB_Context (engaged):\n") ;
    for (int i = 0 ; i < 2 ; i++)
    {
        OK (CONTEXT_SET (ctx, 4)) ;
        OK (CONTEXT_SET (ctx, vals [i])) ;
        OK (CONTEXT_GET (ctx, &k)) ;
        int ok = (k == init_nthreads) ;
        printf ("  nthreads 4, then %-15s reads back %2d, the op runs on %2d threads  %s\n",
            names [i], k, threads_used (), ok ? "ok" : "BUG: not the default") ;
        bad |= !ok ;
    }

    for (int i = 0 ; i < 2 ; i++)
    {
        OK (GxB_Context_set_FP64 (ctx, GxB_CONTEXT_CHUNK, 1000)) ;
        OK (GxB_Context_set_FP64 (ctx, GxB_CONTEXT_CHUNK, (double) vals [i])) ;
        OK (GxB_Context_get_FP64 (ctx, GxB_CONTEXT_CHUNK, &x)) ;
        printf ("  chunk 1000, then %-15s reads back %g (control)\n", names [i], x) ;
    }

    CHECK (!bad) ;

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

