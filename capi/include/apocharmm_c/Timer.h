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
 * @brief Declares the C ABI timer interface.
 */

#ifndef __APOCHARMM_C_TIMER_H__
#define __APOCHARMM_C_TIMER_H__

#include "apocharmm_c/Export.h"
#include "apocharmm_c/Status.h"

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Represents an opaque owning handle to a timer.
 *
 * A handle returned by @ref apo_timer_create owns one native Timer, which adds
 * up the elapsed time and the processor time of its start-stop intervals.
 * Release the handle exactly once with @ref apo_timer_destroy. Functions that
 * take a `timer` borrow it for the call.
 *
 * A start while the timer runs keeps the first start time, and a stop while it
 * is stopped adds nothing. The getters include a running interval.
 *
 * Every status-returning function clears the calling thread's previous
 * diagnostic on entry. On failure, call @ref apo_last_error immediately on the
 * same thread.
 *
 * Handles provide no internal synchronization. Do not use one handle from
 * several threads at once.
 *
 * @anchor c_apo_timer
 * @see timer
 */
typedef struct apo_timer apo_timer;

/**
 * @brief Creates a stopped timer with no accumulated time.
 *
 * @param[out] out Non-`NULL` output slot. It is set to `NULL` first and
 * receives a newly owned handle on success.
 *
 * @retval APO_STATUS_OK `*out` received an owned handle.
 * @retval APO_STATUS_INVALID_ARGUMENT `out` is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR Host allocation failed or another C++
 * exception was caught.
 *
 * @post On success, `*out` is non-`NULL` and owned by the caller.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_timer_create(apo_timer **out);

/**
 * @brief Destroys an owning timer handle.
 *
 * @param[in] timer Owned handle to destroy, or `NULL`, which has no effect.
 *
 * @post No exception crosses the C ABI boundary, and a normally returning call
 * keeps the calling thread's previous @ref apo_last_error diagnostic.
 * @warning Do not use a non-`NULL` handle after this call.
 */
APOCHARMM_C_API void apo_timer_destroy(apo_timer *timer);

/**
 * @brief Starts an interval.
 *
 * A call while the timer runs is ignored.
 *
 * @param[in] timer Borrowed live timer handle.
 *
 * @retval APO_STATUS_OK The timer runs.
 * @retval APO_STATUS_INVALID_ARGUMENT `timer` or its native object is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_timer_start(apo_timer *timer);

/**
 * @brief Ends the running interval and adds it to the accumulated times.
 *
 * A call while the timer is stopped is ignored.
 *
 * @param[in] timer Borrowed live timer handle.
 *
 * @retval APO_STATUS_OK The timer is stopped.
 * @retval APO_STATUS_INVALID_ARGUMENT `timer` or its native object is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_timer_stop(apo_timer *timer);

/**
 * @brief Stops the timer and zeroes the accumulated times.
 *
 * @param[in] timer Borrowed live timer handle.
 *
 * @retval APO_STATUS_OK The timer is stopped with no accumulated time.
 * @retval APO_STATUS_INVALID_ARGUMENT `timer` or its native object is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_timer_reset(apo_timer *timer);

/**
 * @brief Reports whether an interval is running.
 *
 * @param[out] running Non-`NULL` output receiving `true` from a start until
 * the next stop or reset.
 * @param[in] timer Borrowed live timer handle.
 *
 * @retval APO_STATUS_OK `*running` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_timer_is_running(bool *running,
                                                const apo_timer *timer);

/**
 * @brief Returns the accumulated elapsed time.
 *
 * @param[out] elapsed_time Non-`NULL` output receiving seconds of wall-clock
 * time over the completed intervals, plus the running interval.
 * @param[in] timer Borrowed live timer handle.
 *
 * @retval APO_STATUS_OK `*elapsed_time` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_timer_get_elapsed_time(double *elapsed_time,
                                                      const apo_timer *timer);

/**
 * @brief Returns the accumulated processor time.
 *
 * @param[out] cpu_time Non-`NULL` output receiving seconds of processor time
 * of the whole process over the completed intervals, plus the running
 * interval.
 * @param[in] timer Borrowed live timer handle.
 *
 * @retval APO_STATUS_OK `*cpu_time` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_timer_get_cpu_time(double *cpu_time,
                                                  const apo_timer *timer);

/**
 * @brief Writes the accumulated times to standard output.
 *
 * The line reads
 * ` TIMER> <label>: ELAPSED TIME= <duration>  CPU TIME= <duration>`, or
 * ` TIMER> ELAPSED TIME= <duration>  CPU TIME= <duration>` without a label.
 * A duration reads, for example, `2 MINUTES 5.30 SECONDS` or
 * `850.25 MILLISECONDS`. The stream is flushed.
 *
 * @param[in] timer Borrowed live timer handle.
 * @param[in] label Borrowed null-terminated text that names the timed work,
 * or `NULL` or an empty string for no label. It is not retained.
 *
 * @retval APO_STATUS_OK The line was written.
 * @retval APO_STATUS_INVALID_ARGUMENT `timer` or its native object is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_timer_print(const apo_timer *timer,
                                           const char *label);

#ifdef __cplusplus
}
#endif

#endif
