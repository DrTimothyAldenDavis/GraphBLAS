function test343
%TEST343 test C=A'*B when a hyperlist includes empty vectors

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test78 ;
fprintf ('test343: C=A''*B with empty vectors in a hyperlist, passed\n') ;

