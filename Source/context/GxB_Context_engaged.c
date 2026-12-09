//------------------------------------------------------------------------------
// GxB_Context_engaged: return the Context for this user thread
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GxB_Context_engaged returns the currently engaged Context object for the
// calling user thread.  The Context remains engaged.  It can be modified by
// the caller with GxB_Context_set_* methods, and queried with
// GxB_Context_get_* methods, while remaining engaged.

// If the thread has not engaged its own Context, or if it has engaged the
// global GxB_CONTEXT_WORLD object, then GxB_CONTEXT_WORLD is returned.

// Error cases:
// if Context_handle is NULL on input, GrB_NULL_POINTER is returned.

// FIXME: new API, discuss this.

#include "GB.h"

GrB_Info GxB_Context_engaged        // return engaged Context
(
    GxB_Context *Context_handle     // current Context of calling thread
)
{ 
    return (GB_Context_engaged (Context_handle)) ;
}

