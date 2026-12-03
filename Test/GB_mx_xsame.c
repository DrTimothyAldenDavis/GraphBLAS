//------------------------------------------------------------------------------
// GB_mx_xsame: check if two arrays are equal (ignoring zombies)
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_mex.h"

bool GB_mx_xsame    // true if arrays X and Y are the same (ignoring zombies)
(
    char *X,    bool X_iso,
    char *Y,    bool Y_iso,
    int8_t *Xb,     // bitmap of X and Y (NULL if no bitmap)
    int64_t len,    // length of X and Y
    size_t s,       // size of each entry of X and Y
    void *I,        // row indices (for zombies), same length as X and Y
    bool I_is_32    // true if I is 32-bit, false if 64-bit
)
{

    if (X == Y) return (true) ;
    if (X == NULL) return (false) ;
    if (Y == NULL) return (false) ;
    int32_t *I32 = (int32_t *) ((I_is_32) ? I : NULL) ;
    int64_t *I64 = (int64_t *) ((I_is_32) ? NULL : I) ;
    for (int64_t i = 0 ; i < len ; i++)
    {
        if (Xb != NULL && Xb [i] == 0)
        {
            // ignore X [i] and Y [i] if they are not in the bitmap
            continue ;
        }
        // check X [i] and Y [i], but ignore zombies
        if (I == NULL || ((I_is_32) ? I32 [i] : I64 [i]) >= 0)
        {
            if (!GB_mx_same (X+(X_iso ? 0:(i*s)), Y+(Y_iso ? 0:(i*s)), s))
            {
                return (false) ;
            }
        }
    }
    return (true) ;
}

