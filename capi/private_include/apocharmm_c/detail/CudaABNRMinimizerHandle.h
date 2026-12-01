// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#ifndef __APOCHARMM_C_DETAIL_CUDA_ABNR_MINIMIZER_HANDLE_H__
#define __APOCHARMM_C_DETAIL_CUDA_ABNR_MINIMIZER_HANDLE_H__

#include "apocharmm_c/CudaABNRMinimizer.h"
#include "apocharmm_c/detail/CudaMinimizerHandle.h"

#include "CudaABNRMinimizer.h"

#include <memory>

struct apo_cuda_abnr_minimizer {
  std::shared_ptr<CudaABNRMinimizer> object = nullptr;
  apo_cuda_minimizer base;
};

#endif
