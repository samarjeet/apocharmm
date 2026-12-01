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
 * @brief Declares the C ABI steepest-descent minimizer interface.
 */

#ifndef __APOCHARMM_C_CUDA_STEEPEST_DESCENT_MINIMIZER_H__
#define __APOCHARMM_C_CUDA_STEEPEST_DESCENT_MINIMIZER_H__

#include "apocharmm_c/CudaMinimizer.h"
#include "apocharmm_c/Export.h"
#include "apocharmm_c/Status.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Owns a native steepest-descent minimizer, CHARMM's `MINI SD`.
 *
 * Destroy the handle with @ref apo_cuda_steepest_descent_minimizer_destroy.
 * Its embedded base view is borrowed and valid only while this concrete handle
 * remains alive. The settings and @ref apo_cuda_minimizer_minimize go through
 * that base view.
 *
 * Status calls clear the current thread's diagnostic at entry. On failure,
 * call @ref apo_last_error immediately on the same thread.
 *
 * @anchor c_apo_cuda_steepest_descent_minimizer
 * @see cuda_minimizers
 */
typedef struct apo_cuda_steepest_descent_minimizer
    apo_cuda_steepest_descent_minimizer;

/**
 * @brief Creates a steepest-descent minimizer with CHARMM's defaults.
 *
 * @param[out] out Non-`NULL` output slot set to `NULL` before construction.
 *
 * @retval APO_STATUS_OK A newly owned handle was written to `*out`.
 * @retval APO_STATUS_INVALID_ARGUMENT `out` is `NULL`.
 * @retval APO_STATUS_CUDA_ERROR The CUDA stream could not be created.
 * @retval APO_STATUS_RUNTIME_ERROR Host allocation or another unexpected C++
 * exception failed.
 *
 * @post On failure after output-slot validation, `*out` is `NULL`.
 */
APOCHARMM_C_API apo_status apo_cuda_steepest_descent_minimizer_create(
    apo_cuda_steepest_descent_minimizer **out);

/**
 * @brief Destroys a steepest-descent minimizer handle.
 *
 * @param[in] minimizer Owned handle to release, or `NULL`.
 *
 * The function is non-throwing. Successful destruction preserves an existing
 * thread-local diagnostic.
 */
APOCHARMM_C_API void apo_cuda_steepest_descent_minimizer_destroy(
    apo_cuda_steepest_descent_minimizer *minimizer);

/**
 * @brief Returns the borrowed embedded base-minimizer view.
 *
 * @param[out] out Non-`NULL` output slot set to `NULL` before validation.
 * @param[in] minimizer Borrowed live concrete handle.
 *
 * @retval APO_STATUS_OK `*out` points to the embedded base view.
 * @retval APO_STATUS_INVALID_ARGUMENT `out`, `minimizer`, or its native object
 * is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure after output-slot validation, `*out` is `NULL`.
 * @warning Do not destroy the returned view or use it after `minimizer` is
 * destroyed.
 */
APOCHARMM_C_API apo_status
apo_cuda_steepest_descent_minimizer_as_cuda_minimizer(
    apo_cuda_minimizer **out, apo_cuda_steepest_descent_minimizer *minimizer);

#ifdef __cplusplus
}
#endif

#endif
