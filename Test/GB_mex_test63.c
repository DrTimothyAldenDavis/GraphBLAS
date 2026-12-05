//------------------------------------------------------------------------------
// GB_mex_test63: deserialize a mangled blob
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In GraphBLAS v10.5.3 and earlier: A single-bit flip in a serialized blob's
// header can crash deserialize, and GxB_Serialized_get_* (GrB_get on a blob),
// instead of their returning GrB_INVALID_OBJECT.
//
// GxB_Matrix_serialize writes a 160-byte header (GB_BLOB_HEADER_SIZE) holding
// the integer counts and byte lengths of the five compressed arrays (Cp, Ch,
// Cb, Ci, Cx): each array's *_len (int64, bytes) and *_nblocks (int32, number
// of compressed blocks).  GB_deserialize validates the typecode, the 32-bit
// integer flags, and the total blob size against a copy stored in the header,
// but it does not range-check the per-array counts and lengths before using
// them:
//
//   * GB_BLOB_READS (in GB_serialize.h) points an array of *_nblocks uint64_t
//     block sizes straight into the blob (Sblocks = blob + s) and advances s
//     by nblocks * 8, with no check that those bytes are inside the blob.  A
//     corrupted *_nblocks (it is read as int32, so a flipped high bit makes it
//     negative or huge) then makes GB_deserialize_from_blob read Sblocks
//     [nblocks-1] out of bounds, and the running offset s becomes garbage.
//   * The *_len fields feed GB_MALLOC_MEMORY and the partition of the output
//     array.
//
// The user guide (GraphBLAS_UserGuide, "Serialize/deserialize methods") says
// deserialize does "a few basic checks so that no out-of-bounds access occurs
// during deserialization, but the output matrix or vector itself may still be
// corrupted", and advises a GxB_*_fprint check afterwards.  So a corrupt
// *output* is by design, but an out-of-bounds *access* (a crash) is not: the
// method is meant to stay in bounds and return GrB_INVALID_OBJECT.
//
// GxB_Serialized_get.c (GB_blob_header_get, behind every GxB_Serialized_get_*
// method) parses the header with the same unchecked GB_BLOB_READS, then reads
// Sblocks [nblocks-1] to find where the name strings start.  python-graphblas
// calls GxB_Serialized_get_SIZE (GrB_NAME) before deserializing a blob whose
// type is a UDT, so there the crash is in that call.
//
// This flips each bit of the 160-byte header one at a time and, in a child
// function, either deserializes the result or calls GxB_Serialized_get_SIZE
// on it (two passes).  It records whether the child returned an error (ok),
// was accepted (a deserialized output should then fail an fprint check), or
// crashed (the bug).  This test does not crash if the bug is fixed.
//
// This test exercises the fix for this bug, and it passes in v10.6.0.
// Contributed by Erik Welch; revised by Tim Davis.

#include "GB_mex.h"
#include "GB_mex_errors.h"
#include <unistd.h>

#define HEADER 160              // GB_BLOB_HEADER_SIZE

#define PASS_DESERIALIZE 0
#define PASS_GET 1
#define NPASSES 2

// #define MATRIX_FPRINT_LEVEL GxB_SILENT
   #define MATRIX_FPRINT_LEVEL GxB_SHORT

static const char *pass_name [2] = { "deserialize", "GxB_Serialized_get_SIZE" };

//------------------------------------------------------------------------------
// child: try a blob
//------------------------------------------------------------------------------

// Try one blob in this child function.  Returns 10 if the call returned an
// error, 11 if a deserialize was accepted but failed an fprint check (corrupt
// output, caught), 12 if the call was accepted (and a deserialized output
// passed the check).

#undef  FREE_ALL
#define FREE_ALL                \
{                               \
    GrB_Matrix_free (&A) ;      \
}

static int child
(
    int pass,
    GrB_Type type,
    const void *blob,
    GrB_Index blob_size
)
{
    GrB_Info info ;
    GrB_Matrix A = NULL ;

    if (pass == PASS_GET)
    {
        // what python-graphblas asks for a UDT blob: the size of its GrB_NAME
        size_t name_size = 0 ;
        info = GxB_Serialized_get_SIZE (blob, &name_size, GrB_NAME,
            blob_size) ;
        FREE_ALL ;
        return (info == GrB_SUCCESS ? 12 : 10) ;
    }

    info = GxB_Matrix_deserialize (&A, type, blob, blob_size, NULL) ;
    if (info != GrB_SUCCESS)
    {
        // printf ("pass reject, blob_size %g\n", (double) blob_size) ;
        FREE_ALL ;
        return (10) ;           // rejected, as it should be
    }

    // accepted: the guide says to check the result with a silent fprint
    info = GxB_Matrix_fprint (A, "A", MATRIX_FPRINT_LEVEL, NULL) ;
    // printf ("pass ok: %d\n", info) ;
    FREE_ALL ;
    return (info == GrB_SUCCESS ? 12 : 11) ;
}

//------------------------------------------------------------------------------
// GB_mex_test63 mexFunction
//------------------------------------------------------------------------------

#undef  FREE_ALL
#define FREE_ALL                                        \
{                                                       \
    GrB_Descriptor_free (&desc) ;                       \
    GrB_Matrix_free (&M) ;                              \
    if (buf  != NULL) { free (buf ) ; } buf = NULL ;    \
    if (blob != NULL) { free (blob) ; } blob = NULL ;   \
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
    GrB_Matrix M = NULL ;
    GrB_Descriptor desc = NULL ;
    void *blob = NULL ;
    uint8_t *buf = NULL ;
    bool malloc_debug = GB_mx_get_global (true) ;

    // use malloc/free throughout, because mxMalloc will terminate the
    // mexFunction if is given a huge allocation.  The bit flips can cause
    // the internal blob sizes to be huge.  Those blobs will be invalid.
    // The arena 0 malloc/free will simply return NULL, and not terminate the
    // mexFunction.
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 0, GxB_ARENA_DATA)) ;
    OK (GrB_Global_set_INT32 (GrB_GLOBAL, 0, GxB_ARENA_HEADER)) ;

    bool verbose = false ;
    int ver [3] ;
    OK (GxB_get (GxB_LIBRARY_VERSION, ver)) ;
    printf ("SuiteSparse:GraphBLAS %d.%d.%d\n", ver [0], ver [1], ver [2]) ;

    //--------------------------------------------------------------------------
    // build a small reference matrix and serialize it (no compression, so the
    // header layout is exactly as documented and the blob is small)
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&M, GrB_FP64, 4, 4)) ;
    for (int i = 0 ; i < 4 ; i++)
    {
        OK (GrB_Matrix_setElement_FP64 (M, 1.0 + i, i, i)) ;        // diagonal
    }
    OK (GrB_Matrix_setElement_FP64 (M, 9.0, 0, 3)) ;
    OK (GrB_Matrix_wait (M, GrB_MATERIALIZE)) ;

    // Serialize with no compression where possible, so the 160-byte header is
    // laid out exactly as documented and the blob is small.  Pre-v10 releases
    // reject GxB_COMPRESSION_NONE on the descriptor; fall back to the default
    // (ZSTD) there.  The header fields fuzzed below exist in every version.
    OK (GrB_Descriptor_new (&desc)) ;
    if (GrB_Descriptor_set (desc, GxB_COMPRESSION, GxB_COMPRESSION_NONE)
        != GrB_SUCCESS)
    {
        GrB_Descriptor_free (&desc) ;       // use the default compression
        desc = NULL ;
    }

    GrB_Index blob_size = 0 ;
    OK (GxB_Matrix_serialize (&blob, &blob_size, M, desc)) ;
    printf ("reference blob: %d bytes, header %d bytes\n",
        (int) blob_size, HEADER) ;

    // confirm the clean blob round-trips (and its name can be read)
    for (int pass = 0 ; pass < NPASSES ; pass++)
    {
        printf ("\n%s: %d of %d: \n", pass_name [pass], pass, NPASSES) ;
        if (child (pass, GrB_FP64, blob, blob_size) != 12)
        {
            printf ("FAIL: %s failed on the clean blob\n", pass_name [pass]) ;
            CHECK (0) ;
        }
    }
    printf ("clean blob round-trips.\n") ;

    //--------------------------------------------------------------------------
    // flip each bit of the header, one at a time, and try it in a child
    //--------------------------------------------------------------------------

    printf ("FLIP stage:\nbuf size %g\n", (double) blob_size) ;
    buf = malloc (blob_size) ;

    for (int pass = 0 ; pass < NPASSES ; pass++)
    {
        int n_error = 0, n_accept = 0, n_corrupt = 0 ;
        printf ("\n%s: %d of %d: \n", pass_name [pass], pass, NPASSES) ;

        for (int byte = 0 ; byte < HEADER ; byte++)
        {
            for (int bit = 0 ; bit < 8 ; bit++)
            {
                memcpy (buf, blob, blob_size) ;
                buf [byte] ^= (1 << bit) ;

                fflush (stdout) ;
                int rc = child (pass, GrB_FP64, buf, blob_size) ;
                if (rc == 10)
                {
                    n_error++ ;
                }
                else if (rc == 11)
                {
                    n_corrupt++ ;
                }
                else if (rc == 12)
                {
                    n_accept++ ;
                    if (verbose)
                    {
                        printf ("ACCEPT: byte %3d bit %d: accepted%s\n",
                            byte, bit, pass == PASS_DESERIALIZE ?
                            ", and passed fprint" : "") ;
                    }
                }
                else
                {
                    printf ("FAIL: byte %d bit %d: child exit %d\n",
                        byte, bit, rc) ;
                    CHECK (0) ;
                }
            }
        }

        printf ("%d header bit flips, %s:\n", HEADER * 8, pass_name [pass]) ;
        printf ("  %4d returned an error (GrB_INVALID_OBJECT etc.)\n",
            n_error) ;
        if (pass == PASS_DESERIALIZE)
        {
            printf ("  %4d accepted, output caught corrupt by fprint\n",
                n_corrupt) ;
            printf ("  %4d accepted, output passed fprint (plausible "
                "re-encoding)\n", n_accept) ;
        }
        else
        {
            printf ("  %4d accepted\n", n_accept) ;
        }
    }

    //--------------------------------------------------------------------------
    // finalize GraphBLAS
    //--------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
}

