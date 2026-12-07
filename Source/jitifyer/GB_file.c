//------------------------------------------------------------------------------
// GB_file.c: portable file I/O
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// These methods provide portable file I/O functions in support of the JIT.  If
// the JIT is disabled at compile time, these functions do nothing.

// Windows references:
// https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/mkdir-wmkdir

// gethostname requires POSIX.1-2001 or later
#undef  _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L

#include "GB.h"
#include "jitifyer/GB_file.h"

#ifndef NJIT

    #include <fcntl.h>
    #include <sys/types.h>
    #include <sys/stat.h>
    #include <errno.h>

    #if GB_WINDOWS

        // Windows
        #include <io.h>
        #include <direct.h>
        #include <windows.h>
        #define GB_MKDIR(path)  _mkdir (path)

    #else

        // POSIX
        #include <unistd.h>
        #include <dlfcn.h>
        #define GB_MKDIR(path)  mkdir (path, S_IRWXU)

    #endif

#endif

//------------------------------------------------------------------------------
// GB_file_mkdir: create a directory
//------------------------------------------------------------------------------

// Create a directory, including all parent directories if they do not exist.
// Returns true if the directory already exists or if it was successfully
// created.  Returns true if the JIT is disabled (the directory is not created
// but also not needed in that case).  Returns false on error.

bool GB_file_mkdir (char *path)
{
    if (path == NULL)
    { 
        // invalid input
        return (false) ;
    }

    #ifdef NJIT
    {
        // JIT disabled; do not create the directory but do not return an error
        return (true) ;
    }
    #else
    {
        // create all the leading directories
        int result = 0 ;
        bool first = true ;
        for (char *p = path ; *p ; p++)
        {
            // look for a file separator
            if (*p == '/' || *p == '\\')
            {
                // found a file separator
                if (!first)
                { 
                    // terminate the path at this file separator
                    char save = *p ;
                    *p = '\0' ;
                    // construct the directory at this path
                    result = GB_MKDIR (path) ;
                    // err = (result == -1) ? errno : 0 ;
                    // restore the path
                    *p = save ;
                }
                first = false ;
            }
        }

        // create the final directory
        result = GB_MKDIR (path) ;
        int err = (result == -1) ? errno : 0 ;
        return (err == 0 || err == EEXIST) ;
    }
    #endif
}

//------------------------------------------------------------------------------
// GB_file_dlopen: open a dynamic library
//------------------------------------------------------------------------------

void *GB_file_dlopen (char *library_name)
{ 
    #ifdef NJIT
    {
        // JIT disabled
        return (NULL) ;
    }
    #elif GB_WINDOWS
    {
        // open a Windows dll
        HINSTANCE hdll = LoadLibrary (library_name) ;
        return ((void *) hdll) ;
    }
    #else
    {
        // open a POSIX dynamic library
        return (dlopen (library_name, RTLD_NOW)) ;
    }
    #endif
}

//------------------------------------------------------------------------------
// GB_file_dlsym: get a function pointer from a dynamic library
//------------------------------------------------------------------------------

void *GB_file_dlsym (void *dl_handle, char *symbol)
{ 
    #ifdef NJIT
    {
        // JIT disabled
        return (NULL) ;
    }
    #elif GB_WINDOWS
    {
        // lookup a symbol in a Windows dll
        void *p = (void *) GetProcAddress (dl_handle, symbol) ;
        return ((void *) p) ;
    }
    #else
    {
        // lookup a symbol in a POSIX dynamic library
        return (dlsym (dl_handle, symbol)) ;
    }
    #endif
}

//------------------------------------------------------------------------------
// GB_file_dlclose: close a dynamic library
//------------------------------------------------------------------------------

void GB_file_dlclose (void *dl_handle)
{ 
    if (dl_handle != NULL)
    {
        #ifdef NJIT
        {
            // JIT disabled: do nothing
        }
        #elif GB_WINDOWS
        {
            // close a Windows dll
            FreeLibrary (dl_handle) ;
        }
        #else
        {
            // close a POSIX dynamic library
            dlclose (dl_handle) ;
        }
        #endif
    }
}

//------------------------------------------------------------------------------
// GB_getpid: get process id
//------------------------------------------------------------------------------

int64_t GB_getpid (void)
{ 
    #ifdef NJIT
    {
        // JIT disabled; GraphBLAS does not require getpid
        return (-1) ;
    }
    #elif GB_WINDOWS
    {
        return ((int64_t) GetCurrentProcessId ( )) ;
    }
    #else
    {
        return ((int64_t) getpid ( )) ;
    }
    #endif
}

//------------------------------------------------------------------------------
// GB_gethostname: get name of this computer
//------------------------------------------------------------------------------

void GB_gethostname (char hostname [GB_HOSTNAME_LEN])
{ 
    // clear the hostname
    memset (hostname, 0, GB_HOSTNAME_LEN) ;

    // get the hostname
    bool ok ;
    #ifdef NJIT
    {
        // JIT disabled; GraphBLAS does not require the hostname
        ok = false ;
    }
    #elif GB_WINDOWS
    {
        DWORD size = GB_HOSTNAME_LEN ;
        ok = GetComputerNameExA (ComputerNameDnsHostname, hostname, &size) ;
    }
    #else
    {
        int status = gethostname (hostname, GB_HOSTNAME_LEN) ;
        ok = (status == 0) ;
    }
    #endif

    if (!ok)
    {
        // unable to determine the hostname (or not needed if NJIT defined)
        hostname [0] = '\0' ;
    }

    // ensure the hostname is null-terminated
    hostname [GB_HOSTNAME_LEN-1] = '\0' ;
}

//------------------------------------------------------------------------------
// GB_rename: rename a file
//------------------------------------------------------------------------------

// The source_path and dest_path are on the same file-system.  GB_rename is
// gauranteed to be atomic on Linux/Mac.  It is essentially atomic on Windows
// since MoveFileExA is atomic if source and destination are on the same
// filesystem (but not FAT/exFAT), and if the file is not multi-GB in size.

bool GB_rename (char *source_path, char *dest_path)
{ 
    bool ok ;
    #ifdef NJIT
    {
        // JIT disabled; GraphBLAS does not require the rename method
        ok = false ;
    }
    #elif GB_WINDOWS
    {
        // More nasty workarounds for poorly-designed Windows methods.  The
        // Windows rename(...) is garbage.  It fails if the destination already
        // exists, so use MoveFileExA instead.  That method allows for a flag
        // to get the "replace existing" behavior of the POSIX rename method.
        // The only way this can fail is if the file is HUGE, but the JIT
        // kernels and source files that GraphBLAS uses are all modest in size.
        // So MoveFileExA with MOVEFILE_REPLACE_EXISTING is a suitable
        // replacement for the POSIX rename, for its use in GraphBLAS.
        ok = MoveFileExA (source_path, dest_path, MOVEFILE_REPLACE_EXISTING) ;
    }
    #else
    {
        // POSIX rename(...), which succeeds if the destination already exists
        int status = rename (source_path, dest_path) ;
        ok = (status == 0) ;
    }
    #endif
    return (ok) ;
}

