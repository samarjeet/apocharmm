// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#ifndef __APOCHARMM_C_DETAIL_TIMER_HANDLE_H__
#define __APOCHARMM_C_DETAIL_TIMER_HANDLE_H__

#include "apocharmm_c/Timer.h"

#include "Timer.h"

#include <memory>

/**
 * @brief Defines the private owning state behind the opaque timer handle.
 *
 * Successful C construction allocates this structure and stores one shared
 * owner of a native Timer. Public functions borrow the structure and never
 * copy or transfer ownership. C callers see only the incomplete public typedef
 * and never access this definition or member directly.
 */
struct apo_timer {
  /** Retains shared ownership of the native Timer object. */
  std::shared_ptr<Timer> object = nullptr;
};

#endif
