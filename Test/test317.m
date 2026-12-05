function test317
%TEST317 test accum into dense C with zero inner dimension

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test58 ;
fprintf ('test317: C<M>+=A*B with C dense, zero inner dimension, passed\n') ;

