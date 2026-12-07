// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#ifndef __APOCHARMM_C_DETAIL_CUDA_MINIMIZER_HANDLE_H__
#define __APOCHARMM_C_DETAIL_CUDA_MINIMIZER_HANDLE_H__

#include "apocharmm_c/CudaMinimizer.h"

#include "CharmmContext.h"
#include "CudaMinimizer.h"

#include <memory>

struct apo_cuda_minimizer {
  std::shared_ptr<CharmmContext> context = nullptr;
  std::shared_ptr<CudaMinimizer> object = nullptr;
};

#endif
