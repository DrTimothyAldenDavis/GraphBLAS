//------------------------------------------------------------------------------
// GB_mex_stats_clear: clear the stats
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Clears the global counters of each kind of kernel, for Tcov.  Does nothing
// if test coverage is not enabled.

#include "GB_mex.h"

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{
    GB_Context_stats_clear (GxB_CONTEXT_WORLD) ;
}

