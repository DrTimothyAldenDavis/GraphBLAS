//------------------------------------------------------------------------------
// GB_pji_controls: get the pji_controls from a matrix
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#ifndef GB_PJI_CONTROLS_H
#define GB_PJI_CONTROLS_H

static inline void GB_pji_controls
(
    // output
    int C_pji_controls [3], // controls which integer sizes to use for pji
    // inputs
    GrB_Matrix C            // matrix to extract the controls from, or NULL
)
{

    //--------------------------------------------------------------------------
    // get the controls from the matrix
    //--------------------------------------------------------------------------

    if (C == NULL)
    {
        memset (C_pji_controls, 0, 3 * sizeof (int)) ;
    }
    else
    {
        C_pji_controls [0] = C->p_control ;
        C_pji_controls [1] = C->j_control ;
        C_pji_controls [2] = C->i_control ;
    }

    //--------------------------------------------------------------------------
    // use global settings if any controls are zero
    //--------------------------------------------------------------------------

    if (C_pji_controls [0] == 0)
    {
        C_pji_controls [0] = GB_Global_p_control_get ( ) ;
    }

    if (C_pji_controls [1] == 0)
    {
        C_pji_controls [1] = GB_Global_j_control_get ( ) ;
    }

    if (C_pji_controls [2] == 0)
    {
        C_pji_controls [2] = GB_Global_i_control_get ( ) ;
    }
}

#endif

