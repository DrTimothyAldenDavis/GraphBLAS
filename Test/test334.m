function test334
%TEST334 test C(:,:) = scalar when C has a zombie and is jumbled

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test75 ;
fprintf ('test334: C(:,:) = scalar, passed\n') ;

