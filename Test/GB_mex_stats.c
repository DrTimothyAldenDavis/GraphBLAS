//------------------------------------------------------------------------------
// GB_mex_stats: return the current stats
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// If test coverage is enabled (Tcov), this mexFunction returns the global
// counters of each kind of kernel.  Otherwise, it returns all zeros.

// Usage: stats = GB_mex_stats ;

#include "GB_mex.h"

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{
    pargout [0] = mxCreateNumericMatrix (1, GB_STATS_SIZE, mxINT64_CLASS, mxREAL) ;
    int64_t *stats = (int64_t *) mxGetData (pargout [0]) ;
    GB_Context_stats_get (GxB_CONTEXT_WORLD, stats) ;
}

