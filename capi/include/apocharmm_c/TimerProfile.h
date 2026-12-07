// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

/**
 * @file
 * @brief Declares the C ABI timer-profile interface.
 */

#ifndef __APOCHARMM_C_TIMER_PROFILE_H__
#define __APOCHARMM_C_TIMER_PROFILE_H__

#include "apocharmm_c/Export.h"
#include "apocharmm_c/Status.h"

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Turns the timer report at program exit on or off.
 *
 * The report holds the timer profile, one throughput line per integrator that
 * took steps, and the job accounting. The first call that turns it on
 * registers a `std::atexit()` handler, which prints the report to standard
 * output at exit while it is enabled. The Python package turns it on when it
 * loads the library.
 *
 * @param[in] enabled Whether the report prints at exit.
 *
 * @retval APO_STATUS_OK The setting was stored.
 * @retval APO_STATUS_RUNTIME_ERROR The exit handler could not be registered,
 * or another C++ exception was caught. The setting is then unchanged.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 * @see timer
 */
APOCHARMM_C_API apo_status
apo_timer_profile_set_report_enabled(const bool enabled);

/**
 * @brief Reports whether the timer report prints at program exit.
 *
 * @param[out] enabled Non-`NULL` output receiving the setting; `false` until
 * @ref apo_timer_profile_set_report_enabled turns the report on.
 *
 * @retval APO_STATUS_OK `*enabled` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT `enabled` is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_timer_profile_is_report_enabled(bool *enabled);

/**
 * @brief Writes the timer report to standard output now.
 *
 * The report describes the time since the library was loaded. The stream is
 * flushed, and the report at exit stays as set.
 *
 * @retval APO_STATUS_OK The report was written.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_timer_profile_print_report(void);

#ifdef __cplusplus
}
#endif

#endif
