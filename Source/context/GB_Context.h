//------------------------------------------------------------------------------
// GB_Context.h: definitions for the GraphBLAS Context
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#ifndef GB_CONTEXT_H
#define GB_CONTEXT_H

GrB_Info GB_Context_engage    (GxB_Context Context) ;
GrB_Info GB_Context_disengage (GxB_Context Context) ;

int      GB_Context_nthreads_max (void) ;
int      GB_Context_nthreads_max_get (GxB_Context Context) ;
void     GB_Context_nthreads_max_set (GxB_Context Context, int nthreads_max) ;

int      GB_Context_data_arena (void) ;
int      GB_Context_data_arena_get (GxB_Context Context) ;
GrB_Info GB_Context_data_arena_set (GxB_Context Context, int arena) ;

int      GB_Context_header_arena (void) ;
int      GB_Context_header_arena_get (GxB_Context Context) ;
GrB_Info GB_Context_header_arena_set (GxB_Context Context, int arena) ;

double   GB_Context_chunk (void) ;
double   GB_Context_chunk_get (GxB_Context Context) ;
void     GB_Context_chunk_set (GxB_Context Context, double chunk) ;

int32_t GB_Context_gpu_ids_get          // return # of GPUs to use
(
    GxB_Context Context,
    int32_t gpu_ids [GxB_NARENAS_GPU]   // list of GPU ids to use
) ;

int32_t GB_Context_gpu_ids              // return # of GPUs to use
(
    int32_t gpu_ids [GxB_NARENAS_GPU]   // list of GPU ids to use
) ;

GrB_Info GB_Context_gpu_ids_set
(
    GxB_Context Context,
    int32_t gpu_ids [GxB_NARENAS_GPU],  // list of GPU ids to use
    int32_t ngpus                       // # of GPUs to use
) ;

void GB_Context_disable (void) ;        // disable all Context methods

GrB_Info GB_Context_engaged
(
    GxB_Context *Context_handle         // returns currently engaged Context
) ;

// Context statistics
#define GB_STATS_FACTORY        0   /* CPU factory kernel */
#define GB_STATS_JIT            1   /* CPU JIT kernel */
#define GB_STATS_PREJIT         2   /* CPU PreJIT kernel */
#define GB_STATS_GENERIC        3   /* generic kernel (CPU only) */
#define GB_STATS_CUDA_FACTORY   4   /* CUDA JIT kernel */
#define GB_STATS_CUDA_JIT       5   /* CUDA JIT kernel */
#define GB_STATS_CUDA_PREJIT    6   /* CUDA PreJIT kernel */

void GB_Context_stats (int kind) ;
void GB_Context_stats_get (GxB_Context Context, int64_t *stats) ;
void GB_Context_stats_clear (GxB_Context Context) ;

#endif


