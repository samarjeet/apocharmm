// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#ifndef __APOCHARMM_C_DETAIL_CUDA_STEEPEST_DESCENT_MINIMIZER_HANDLE_H__
#define __APOCHARMM_C_DETAIL_CUDA_STEEPEST_DESCENT_MINIMIZER_HANDLE_H__

#include "apocharmm_c/CudaSteepestDescentMinimizer.h"
#include "apocharmm_c/detail/CudaMinimizerHandle.h"

#include "CudaSteepestDescentMinimizer.h"

#include <memory>

struct apo_cuda_steepest_descent_minimizer {
  std::shared_ptr<CudaSteepestDescentMinimizer> object = nullptr;
  apo_cuda_minimizer base;
};

#endif
