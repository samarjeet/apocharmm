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
 * @brief Declares the C ABI velocity Verlet integrator interface.
 */

#ifndef __APOCHARMM_C_CUDA_VELOCITY_VERLET_INTEGRATOR_H__
#define __APOCHARMM_C_CUDA_VELOCITY_VERLET_INTEGRATOR_H__

#include "apocharmm_c/CudaIntegrator.h"
#include "apocharmm_c/Export.h"
#include "apocharmm_c/Status.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Owns a native constant-energy velocity Verlet CUDA integrator.
 *
 * Destroy the handle with @ref apo_cuda_velocity_verlet_integrator_destroy.
 * Its embedded base view is borrowed and valid only while this concrete handle
 * remains alive. The temperature, pressure, frequency, and propagation
 * functions take that base view; see @ref c_apo_cuda_integrator.
 *
 * Status calls clear the current thread's diagnostic at entry. On failure,
 * call @ref apo_last_error immediately on the same thread.
 *
 * @anchor c_apo_cuda_velocity_verlet_integrator
 * @see cuda_integrators
 */
typedef struct apo_cuda_velocity_verlet_integrator
    apo_cuda_velocity_verlet_integrator;

/**
 * @brief Creates a velocity Verlet integrator.
 *
 * @param[out] out Non-`NULL` output slot set to `NULL` before construction.
 * @param[in] time_step Finite positive time step in picoseconds.
 *
 * @retval APO_STATUS_OK A newly owned handle was written to `*out`.
 * @retval APO_STATUS_INVALID_ARGUMENT `out` is `NULL`, or `time_step` is
 * non-finite or not positive.
 * @retval APO_STATUS_CUDA_ERROR CUDA stream or fixed-state allocation failed.
 * @retval APO_STATUS_RUNTIME_ERROR Host allocation or another unexpected C++
 * exception occurred.
 *
 * @post On failure after output-slot validation, `*out` is `NULL`.
 */
APOCHARMM_C_API apo_status apo_cuda_velocity_verlet_integrator_create(
    apo_cuda_velocity_verlet_integrator **out, const double time_step);

/**
 * @brief Destroys a velocity Verlet integrator handle.
 *
 * @param[in] integrator Owned handle to release, or `NULL`.
 *
 * The function is non-throwing. Successful destruction preserves an existing
 * thread-local diagnostic.
 */
APOCHARMM_C_API void apo_cuda_velocity_verlet_integrator_destroy(
    apo_cuda_velocity_verlet_integrator *integrator);

/**
 * @brief Returns the borrowed embedded base-integrator view.
 *
 * @param[out] out Non-`NULL` output slot set to `NULL` before validation.
 * @param[in] integrator Borrowed live concrete handle.
 *
 * @retval APO_STATUS_OK `*out` points to the embedded base view.
 * @retval APO_STATUS_INVALID_ARGUMENT `out`, `integrator`, or its native object
 * is `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure after output-slot validation, `*out` is `NULL`.
 * @warning Do not destroy the returned view or use it after `integrator` is
 * destroyed.
 */
APOCHARMM_C_API apo_status
apo_cuda_velocity_verlet_integrator_as_cuda_integrator(
    apo_cuda_integrator **out, apo_cuda_velocity_verlet_integrator *integrator);

#ifdef __cplusplus
}
#endif

#endif
