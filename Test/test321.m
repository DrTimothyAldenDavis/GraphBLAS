function test321
%TEST321 test build when JIT fails

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test62 (0) ; % with no error fallback
GB_mex_test62 (1) ; % with error fallback
fprintf ('test321: build when JIT fails, passed\n') ;

