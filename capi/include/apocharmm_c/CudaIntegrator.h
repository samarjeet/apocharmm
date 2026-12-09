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
 * @brief Declares the C ABI base CUDA-integrator interface.
 */

#ifndef __APOCHARMM_C_CUDA_INTEGRATOR_H__
#define __APOCHARMM_C_CUDA_INTEGRATOR_H__

#include "apocharmm_c/CharmmContext.h"
#include "apocharmm_c/Export.h"
#include "apocharmm_c/Status.h"
#include "apocharmm_c/Subscriber.h"

#include <stddef.h>

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Represents a borrowed polymorphic CUDA-integrator view.
 *
 * A concrete integrator handle embeds this view. Obtain it with the concrete
 * `_as_cuda_integrator` function and keep the concrete owner alive for the
 * entire period of use. This type has no destroy function and must not be freed
 * by the caller.
 *
 * Functions in this header borrow the view for one call. Context attachment
 * retains the shared native context. Subscription retains the shared native
 * subscriber. The C pointers themselves are not retained.
 *
 * The temperature and pressure functions apply to every concrete integrator.
 * A step computes the pressure only when the pressure frequency selects it or
 * a subscriber that reports after it needs the pressure; the Langevin piston
 * computes it in every step and at every run start that has none, and a run
 * that such a subscriber starts also computes the pressure of its starting
 * state. The pressure getters report the latest computed values and fail with
 * `APO_STATUS_NOT_INITIALIZED` when no pressure exists.
 *
 * Status-returning calls clear the calling thread's previous diagnostic at
 * entry. On failure, call @ref apo_last_error immediately on the same thread.
 * Its returned pointer is borrowed and is invalidated by the next
 * diagnostic-changing C ABI call on that thread.
 *
 * The view provides no internal synchronization. Do not overlap propagation,
 * restart loading, mutation, subscription, unsubscription, or destruction
 * involving the same native integrator or context from multiple threads.
 *
 * @anchor c_apo_cuda_integrator
 * @see cuda_integrators
 * @see subscriber
 */
typedef struct apo_cuda_integrator apo_cuda_integrator;

/**
 * @brief Sets the public integrator time step.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] time_step Finite positive time step in picoseconds.
 *
 * @retval APO_STATUS_OK The time-step scalar was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, or `time_step` is non-finite or not positive.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception crossed the C
 * ABI boundary.
 *
 * @post On failure, the previous time-step scalar is unchanged.
 * @warning Existing constraint and concrete-integrator derived state is not
 * reinitialized.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_set_time_step(
    apo_cuda_integrator *integrator, const double time_step);

/**
 * @brief Attaches a context and initializes concrete integrator state.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] context Borrowed live context handle. The C handle is not
 * retained; the shared native context is retained on success.
 *
 * @retval APO_STATUS_OK The context was retained and concrete initialization
 * completed.
 * @retval APO_STATUS_INVALID_ARGUMENT Either handle or native object is `NULL`,
 * or a context was already attached.
 * @retval APO_STATUS_NOT_INITIALIZED The context atom count or a concrete
 * initialization prerequisite, such as piston crystal type, is absent.
 * @retval APO_STATUS_NOT_IMPLEMENTED The direct base initialization hook was
 * reached, or the concrete integrator does not support the context's state,
 * as the Langevin piston does not support fixed atoms.
 * @retval APO_STATUS_CUDA_ERROR CUDA allocation, setup, transfer, launch, or
 * synchronization failed.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected exception or explicitly
 * categorized concrete runtime failure occurred.
 *
 * @post On success, the source C context handle may be destroyed without
 * invalidating the integrator's native context.
 * @post On failure, the C base view does not retain the context. Native
 * per-atom storage resized before the failure can remain resized.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_set_charmm_context(
    apo_cuda_integrator *integrator, apo_charmm_context *context);

/**
 * @brief Sets the nonbonded neighbor-list update interval or heuristic.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] frequency Nonzero number of steps. A positive value rebuilds the
 * list every `frequency` steps; a negative value tests every `-frequency`
 * steps whether an atom has moved by more than half the buffer between the
 * cutoff and `ctofnb` since the last rebuild, and rebuilds the list when one
 * has. The default, `-1`, tests every step; the test needs a buffer of at
 * least 1 angstrom.
 *
 * @retval APO_STATUS_OK The interval was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, or `frequency` is zero.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_set_nonbonded_list_update_frequency(
    apo_cuda_integrator *integrator, const int frequency);

/**
 * @brief Sets the interval of the image updates.
 *
 * An image update moves every molecule whose center has left the primary
 * cell back into it and rebuilds the nonbonded list.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] frequency Nonzero number of steps. A positive value updates the
 * images every `frequency` steps, 50 by default; a negative value updates
 * them whenever the nonbonded-list heuristic asks for a rebuild.
 *
 * @retval APO_STATUS_OK The interval was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, or `frequency` is zero.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_set_image_update_frequency(
    apo_cuda_integrator *integrator, const int frequency);

/**
 * @brief Sets the center-of-mass-removal interval.
 *
 * A leapfrog step whose completed-step count after it is a multiple of
 * `frequency`, and a velocity Verlet step whose count before it is (the first
 * step of a trajectory included), remove the net translation along x, y, and
 * z, or along x only under P21, restart the running temperature averages,
 * and reset a Nose-Hoover heat bath; a leapfrog start-up also removes the net
 * translation from the velocities. No motion is removed while atoms are
 * fixed, while a harmonic restraint holds atoms in place, or for Langevin
 * dynamics.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] frequency Non-negative number of steps; zero, the default, turns
 * removal off. Every integrator except the Langevin thermostat needs a
 * positive value to propagate.
 *
 * @retval APO_STATUS_OK The interval was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, or `frequency` is negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_set_remove_center_of_mass_frequency(
    apo_cuda_integrator *integrator, const int frequency);

/**
 * @brief Sets the interval of the steps that always compute the pressure.
 *
 * A step computes the pressure when the completed-step count after it is a
 * multiple of `frequency`, in addition to the steps whose reporting
 * subscribers need it.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] frequency Non-negative number of steps. Zero, the default,
 * computes the pressure only for subscribers that need it. The Langevin
 * piston computes the pressure in every step regardless of this value.
 *
 * @retval APO_STATUS_OK The interval was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, or `frequency` is negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_set_pressure_frequency(
    apo_cuda_integrator *integrator, const int frequency);

/**
 * @brief Sets the largest change of the total energy allowed in one step.
 *
 * While the tolerance is positive, every step computes the energies, and
 * from the third step after a reset of the temperature averages,
 * propagation fails when the high-frequency-corrected total energy changes
 * by more than the tolerance and by more than a tenth of the corrected
 * kinetic energy.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] tolerance Finite non-negative energy in kcal/mol; zero, the
 * default, turns the check off.
 *
 * @retval APO_STATUS_OK The tolerance was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, or `tolerance` is non-finite or negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_set_energy_change_tolerance(
    apo_cuda_integrator *integrator, const double tolerance);

/**
 * @brief Sets the reference temperature.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] temperature Finite non-negative temperature in kelvin.
 *
 * @retval APO_STATUS_OK The temperature was updated, along with coefficients
 * that depend on it, such as the piston's random forces.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle or native object is `NULL`, or
 * `temperature` is non-finite or negative.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration, as for a piston after a crystal-type change.
 * @retval APO_STATUS_CUDA_ERROR Derived coefficients could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_set_reference_temperature(
    apo_cuda_integrator *integrator, const double temperature);

/**
 * @brief Selects the estimator that the instantaneous and average
 * temperatures report.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] flag `true` selects the on-step estimator; `false`, the default,
 * selects the three-point estimator. A Nose-Hoover heat bath also uses the
 * selected estimator.
 *
 * @retval APO_STATUS_OK The selector was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle or native object is `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_use_legacy_temperature(
    apo_cuda_integrator *integrator, const bool flag);

/**
 * @brief Resets the temperature and pressure running averages.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 *
 * @retval APO_STATUS_OK Every average and both sample counts are zero.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle or native object is `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_CUDA_ERROR A device average could not be reset.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_reset_averages(apo_cuda_integrator *integrator);

/**
 * @brief Returns the name of the native integrator's class.
 *
 * @param[out] integrator_name Non-`NULL` output receiving a borrowed pointer to
 * a null-terminated string literal of the library, for example
 * `"CudaLangevinPistonIntegrator"`. The string is never freed and stays valid
 * while the library is loaded; do not modify it.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*integrator_name` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_integrator_name(
    const char **integrator_name, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the nonbonded neighbor-list update interval.
 *
 * @param[out] frequency Non-`NULL` output receiving a positive number of
 * steps between rebuilds, or a negative number of steps between heuristic
 * tests.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*frequency` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_get_nonbonded_list_update_frequency(
    int *frequency, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the interval of the image updates.
 *
 * @param[out] frequency Non-`NULL` output receiving a positive number of steps,
 * or a negative value for updates that follow the nonbonded-list
 * heuristic.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*frequency` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_image_update_frequency(
    int *frequency, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the center-of-mass-removal interval.
 *
 * @param[out] frequency Non-`NULL` output receiving a non-negative number
 * of steps; zero when removal is off.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*frequency` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_get_remove_center_of_mass_frequency(
    int *frequency, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the interval of the steps that always compute the pressure.
 *
 * @param[out] frequency Non-`NULL` output receiving a non-negative number of
 * steps.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*frequency` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_pressure_frequency(
    int *frequency, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the energy-change tolerance.
 *
 * @param[out] tolerance Non-`NULL` output receiving kcal/mol; zero when the
 * check is off.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*tolerance` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_energy_change_tolerance(
    double *tolerance, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the reference temperature.
 *
 * @param[out] temperature Non-`NULL` output receiving kelvin on success.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*temperature` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_reference_temperature(
    double *temperature, const apo_cuda_integrator *integrator);

/**
 * @brief Reports which estimator the selected temperatures use.
 *
 * @param[out] flag Non-`NULL` output receiving `true` for the on-step
 * estimator and `false` for the three-point estimator.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*flag` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_using_legacy_temperature(
    bool *flag, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the wall-clock time of the last completed propagation.
 *
 * @param[out] wall_time Non-`NULL` output receiving the seconds that the last
 * completed @ref apo_cuda_integrator_propagate call took after its argument
 * and readiness checks, or zero before the first completed call.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*wall_time` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_propagation_wall_time(
    double *wall_time, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the wall-clock time of every completed propagation.
 *
 * @param[out] wall_time Non-`NULL` output receiving the sum of the
 * propagation wall times of the completed calls, in seconds; a call that
 * fails adds nothing.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*wall_time` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_total_propagation_wall_time(
    double *wall_time, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the integrator's degrees of freedom.
 *
 * @param[out] num_degrees_of_freedom Non-`NULL` output receiving the
 * context's count minus the net translations that the integrator removes,
 * at least one; zero before a context is attached. The count is updated
 * at attachment, initialization, restart loading, and the start of every
 * propagation.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*num_degrees_of_freedom` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_num_degrees_of_freedom(
    int *num_degrees_of_freedom, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the selected running-average temperature.
 *
 * @param[out] temperature Non-`NULL` output receiving kelvin on success: the
 * average of the estimator that @ref apo_cuda_integrator_use_legacy_temperature
 * selects, or zero for an empty window.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*temperature` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_CUDA_ERROR The averages could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_average_temperature(
    double *temperature, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the selected instantaneous temperature.
 *
 * @param[out] temperature Non-`NULL` output receiving kelvin on success.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*temperature` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED No context is attached, or concrete state
 * no longer matches the context configuration.
 * @retval APO_STATUS_CUDA_ERROR The kinetic energy could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_instantaneous_temperature(
    double *temperature, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the high-frequency-corrected kinetic energy.
 *
 * @param[out] energy Non-`NULL` output receiving the mean of the
 * kinetic energies of the later half-step velocities of the latest step and
 * of the step before it, in kcal/mol.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*energy` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_CUDA_ERROR The value could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_get_high_frequency_corrected_kinetic_energy(
    double *energy, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the high-frequency correction of the total energy.
 *
 * @param[out] energy Non-`NULL` output receiving the correction
 * of the latest step that computed the energies after a step that also
 * computed them, in kcal/mol; zero before such a step.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*energy` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_CUDA_ERROR The value could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_high_frequency_correction(
    double *energy, const apo_cuda_integrator *integrator);

/**
 * @brief Returns the high-frequency-corrected total energy.
 *
 * @param[out] energy Non-`NULL` output receiving the potential
 * energy plus the on-step kinetic energy plus the high-frequency
 * correction of the same step, in kcal/mol; zero before a step computed
 * the correction.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*energy` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED Concrete state no longer matches the
 * context configuration.
 * @retval APO_STATUS_CUDA_ERROR The value could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_get_high_frequency_corrected_total_energy(
    double *energy, const apo_cuda_integrator *integrator);

/**
 * @brief Copies the latest pressure tensor.
 *
 * @param[out] pressure_tensor Caller buffer receiving nine row-major values in
 * atmospheres.
 * @param[in] pressure_tensor_len Number of elements in `pressure_tensor`; it
 * must be at least 9.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK Nine values were written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle or native object is `NULL`,
 * or the buffer is `NULL` or shorter than nine elements.
 * @retval APO_STATUS_NOT_INITIALIZED No pressure has been computed since the
 * last initialization, restart load, or start from changed coordinates or
 * velocities, or concrete state no longer matches the context configuration.
 * @retval APO_STATUS_CUDA_ERROR The tensor could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid buffer retains its previous contents.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_get_instantaneous_pressure_tensor(
    double *pressure_tensor, const size_t pressure_tensor_len,
    const apo_cuda_integrator *integrator);

/**
 * @brief Returns the latest scalar pressure.
 *
 * @param[out] pressure_scalar Non-`NULL` output receiving atmospheres.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*pressure_scalar` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED No pressure has been computed since the
 * last initialization, restart load, or start from changed coordinates or
 * velocities, or concrete state no longer matches the context configuration.
 * @retval APO_STATUS_CUDA_ERROR The value could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_get_instantaneous_pressure_scalar(
    double *pressure_scalar, const apo_cuda_integrator *integrator);

/**
 * @brief Copies the running-average pressure tensor.
 *
 * The averages cover only the steps that computed the pressure.
 *
 * @param[out] pressure_tensor Caller buffer receiving nine row-major values in
 * atmospheres.
 * @param[in] pressure_tensor_len Number of elements in `pressure_tensor`; it
 * must be at least 9.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK Nine values were written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle or native object is `NULL`,
 * or the buffer is `NULL` or shorter than nine elements.
 * @retval APO_STATUS_NOT_INITIALIZED No pressure has been averaged since the
 * last reset, or concrete state no longer matches the context configuration.
 * @retval APO_STATUS_CUDA_ERROR The tensor could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid buffer retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_average_pressure_tensor(
    double *pressure_tensor, const size_t pressure_tensor_len,
    const apo_cuda_integrator *integrator);

/**
 * @brief Returns the running-average scalar pressure.
 *
 * The average covers only the steps that computed the pressure.
 *
 * @param[out] pressure_scalar Non-`NULL` output receiving atmospheres.
 * @param[in] integrator Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*pressure_scalar` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_NOT_INITIALIZED No pressure has been averaged since the
 * last reset, or concrete state no longer matches the context configuration.
 * @retval APO_STATUS_CUDA_ERROR The value could not be transferred.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_get_average_pressure_scalar(
    double *pressure_scalar, const apo_cuda_integrator *integrator);

/**
 * @brief Reinitializes concrete state using the already attached context.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 *
 * @retval APO_STATUS_OK Concrete initialization completed.
 * @retval APO_STATUS_INVALID_ARGUMENT The handle or native object is `NULL`, or
 * the configured context does not satisfy concrete validation.
 * @retval APO_STATUS_NOT_INITIALIZED No context is attached or a concrete
 * initialization prerequisite, such as a configured crystal type, is absent.
 * @retval APO_STATUS_NOT_IMPLEMENTED The direct base hook was reached, or
 * the concrete integrator does not support the context's state, as the
 * Langevin piston does not support fixed atoms.
 * @retval APO_STATUS_CUDA_ERROR CUDA initialization failed.
 * @retval APO_STATUS_RUNTIME_ERROR Another native failure occurred.
 *
 * @note Call between completed propagation calls after changing the context's
 * crystal type. This rebuilds concrete integration history and RNG state
 * without resetting the completed-step counter, and drops the latest pressure.
 * Friction, RNG seed/sequence, reference temperature/pressure, Nose-Hoover
 * mass, and atomic velocities are retained, except that a leapfrog start-up
 * first removes from the velocities the net motion that dynamics removes and,
 * with holonomic constraints, the start-up constrains the coordinates and
 * recomputes the velocities from the constrained start-up displacements. Every
 * initialization puts a Nose-Hoover heat bath at rest. When the piston layout
 * changes, piston storage is rebuilt with zero masses, and the piston history
 * and the averages are reset; set the new-layout masses afterward. Repeating
 * initialization with an unchanged type preserves the selected masses and
 * friction.
 * @warning Initialization is not transactional. Serialize it with propagation
 * and other access to the same integrator/context. Do not use this operation to
 * resume an exact restart; use
 * @ref apo_cuda_integrator_initialize_from_restart_file for that purpose.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status
apo_cuda_integrator_initialize(apo_cuda_integrator *integrator);

/**
 * @brief Attaches one subscriber.
 *
 * The integrator reads the subscriber's reporting interval whenever it checks
 * its schedule, so a later change of the interval takes effect.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] subscriber Borrowed live subscriber base view. The native
 * subscriber is retained on success; preserve its concrete C owner when the
 * view will later be used for unsubscription.
 *
 * @retval APO_STATUS_OK The native subscriber was retained.
 * @retval APO_STATUS_INVALID_ARGUMENT Either handle or native object is `NULL`,
 * the subscriber is already attached, or subscriber attachment rejects the
 * context or integrator.
 * @retval APO_STATUS_NOT_INITIALIZED The native integrator cannot obtain the
 * shared self-reference required by subscriber attachment.
 * @retval APO_STATUS_RUNTIME_ERROR Host allocation failed or another unexpected
 * C++ exception crossed the boundary.
 *
 * @warning Attachment is not transactional. A failure after installing a
 * backlink can leave partial native state.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_subscribe(
    apo_cuda_integrator *integrator, apo_subscriber *subscriber);

/**
 * @brief Removes one subscriber from the schedule.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] subscriber Borrowed live subscriber view identifying the native
 * subscriber to remove.
 *
 * @retval APO_STATUS_OK The subscriber was removed.
 * @retval APO_STATUS_INVALID_ARGUMENT Either handle or native object is `NULL`,
 * or the subscriber is not currently attached.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception crossed the
 * boundary.
 *
 * @post The removed subscriber retains its previously installed context and
 * integrator backlinks.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_unsubscribe(
    apo_cuda_integrator *integrator, apo_subscriber *subscriber);

/**
 * @brief Propagates dynamics and invokes scheduled subscribers.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] num_steps Positive number of dynamics steps.
 *
 * @retval APO_STATUS_OK Every requested step and matching callback completed.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator` or its native object is
 * `NULL`, `num_steps` is not positive, or a native participant rejects an
 * argument.
 * @retval APO_STATUS_NOT_INITIALIZED Context, force-manager, concrete
 * integrator, or subscriber state is not ready, the center-of-mass
 * interval is zero for an integrator other than the Langevin thermostat,
 * or the nonbonded-list heuristic has a buffer below 1 angstrom.
 * @retval APO_STATUS_NOT_IMPLEMENTED A concrete operation or subscriber reports
 * an unsupported operation.
 * @retval APO_STATUS_CUDA_ERROR A kernel, CUDA allocation, transfer, force
 * calculation, or synchronization failed.
 * @retval APO_STATUS_RUNTIME_ERROR A restart/output operation, the
 * energy-change check, allocation, or another runtime operation failed.
 *
 * @warning Propagation is not transactional. The completed-step counter
 * advances after each successful concrete step. State and output remain
 * observable after a later failure; the failing step may partly modify state.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_propagate(
    apo_cuda_integrator *integrator, const int num_steps);

/**
 * @brief Initializes concrete integrator state from a restart file.
 *
 * @param[in] integrator Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] path Borrowed non-`NULL`, null-terminated path. The string is
 * converted to a native file-system path for the call and is not retained. An
 * empty string reaches native file-open handling.
 *
 * @retval APO_STATUS_OK Compatible state was restored.
 * @retval APO_STATUS_INVALID_ARGUMENT `integrator`, its native object, or
 * `path` is `NULL`, or parsed state is incompatible with configured state.
 * @retval APO_STATUS_NOT_INITIALIZED No context is attached or required
 * concrete state is absent.
 * @retval APO_STATUS_NOT_IMPLEMENTED The direct base restart hook was reached,
 * or the file uses an unsupported dynamics type, crystal label, or extension.
 * @retval APO_STATUS_CUDA_ERROR Restored state could not be allocated,
 * transferred, or synchronized.
 * @retval APO_STATUS_RUNTIME_ERROR The file could not be opened or parsed, or
 * another runtime failure occurred.
 *
 * @post On success, no pressure is held.
 * @warning Restart loading is not transactional. Earlier parsed or transferred
 * state can remain observable after failure.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_integrator_initialize_from_restart_file(
    apo_cuda_integrator *integrator, const char *path);

#ifdef __cplusplus
}
#endif

#endif
