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
 * @brief Declares the C ABI base CUDA-minimizer interface.
 */

#ifndef __APOCHARMM_C_CUDA_MINIMIZER_H__
#define __APOCHARMM_C_CUDA_MINIMIZER_H__

#include "apocharmm_c/CharmmContext.h"
#include "apocharmm_c/Enums.h"
#include "apocharmm_c/Export.h"
#include "apocharmm_c/Status.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Represents a borrowed polymorphic CUDA-minimizer view.
 *
 * A concrete minimizer handle embeds this view. Obtain it with the concrete
 * `_as_cuda_minimizer` function and keep the concrete owner alive for the
 * entire period of use. This type has no destroy function and must not be
 * freed by the caller.
 *
 * Functions in this header borrow the view for one call. Context attachment
 * retains the shared native context; the C pointers themselves are not
 * retained.
 *
 * Status-returning calls clear the calling thread's previous diagnostic at
 * entry. On failure, call @ref apo_last_error immediately on the same thread.
 * Its returned pointer is borrowed and is invalidated by the next
 * diagnostic-changing C ABI call on that thread.
 *
 * The view provides no internal synchronization. Do not overlap minimization,
 * mutation, or destruction involving the same native minimizer or context
 * from multiple threads.
 *
 * @anchor c_apo_cuda_minimizer
 * @see cuda_minimizers
 */
typedef struct apo_cuda_minimizer apo_cuda_minimizer;

/**
 * @brief Attaches the context to minimize.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] context Borrowed live context handle. The C handle is not
 * retained; the shared native context is retained on success.
 *
 * @retval APO_STATUS_OK The context was retained.
 * @retval APO_STATUS_INVALID_ARGUMENT Either handle or native object is `NULL`,
 * or a context was already attached.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception crossed the C
 * ABI boundary.
 *
 * @post On success, the source C context handle may be destroyed without
 * invalidating the minimizer's native context.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_charmm_context(
    apo_cuda_minimizer *minimizer, apo_charmm_context *context);

/**
 * @brief Sets the initial step size.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] step_size Finite positive step size in angstroms.
 *
 * @retval APO_STATUS_OK The step size was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `minimizer` or its native object is
 * `NULL`, or `step_size` is non-finite or not positive.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_step_size(
    apo_cuda_minimizer *minimizer, const double step_size);

/**
 * @brief Sets the number of cycles between `MINI` tables.
 *
 * Zero leaves out the `MINI` tables and the request and exit messages; the
 * final table is always written. A frequency greater than the number of
 * cycles of a minimization acts as zero for that minimization.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] print_frequency Non-negative number of cycles.
 *
 * @retval APO_STATUS_OK The print frequency was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `minimizer` or its native object is
 * `NULL`, or `print_frequency` is negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_print_frequency(
    apo_cuda_minimizer *minimizer, const int print_frequency);

/**
 * @brief Sets the energy tolerance.
 *
 * A minimization stops when the energy change of a cycle is within the
 * tolerance; each method documents its exact test. With zero, steepest
 * descent never stops on this test, and ABNR stops only when the energy is
 * unchanged.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] tolerance Finite non-negative energy in kilocalories per mole.
 *
 * @retval APO_STATUS_OK The tolerance was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `minimizer` or its native object is
 * `NULL`, or `tolerance` is non-finite or negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_energy_tolerance(
    apo_cuda_minimizer *minimizer, const double tolerance);

/**
 * @brief Sets the gradient tolerance.
 *
 * A minimization stops when the RMS gradient is within the tolerance; each
 * method documents its exact test. With zero, steepest descent never stops on
 * this test, and ABNR stops only on a zero gradient.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] tolerance Finite non-negative RMS gradient in kilocalories per
 * mole per angstrom.
 *
 * @retval APO_STATUS_OK The tolerance was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `minimizer` or its native object is
 * `NULL`, or `tolerance` is non-finite or negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_gradient_tolerance(
    apo_cuda_minimizer *minimizer, const double tolerance);

/**
 * @brief Sets the step tolerance.
 *
 * A minimization stops when its step is within the tolerance: steepest
 * descent tests its step size, and ABNR the length of its last step. With
 * zero, the test never stops a minimization.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] tolerance Finite non-negative step size in angstroms.
 *
 * @retval APO_STATUS_OK The tolerance was updated.
 * @retval APO_STATUS_INVALID_ARGUMENT `minimizer` or its native object is
 * `NULL`, or `tolerance` is non-finite or negative.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_step_tolerance(
    apo_cuda_minimizer *minimizer, const double tolerance);

/**
 * @brief Selects where the energy tables and messages go.
 *
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] path Null-terminated filesystem path borrowed for the call and
 * copied by the native minimizer, or `NULL` for standard output. A non-`NULL`
 * string must be nonempty. The file is created or truncated now, and every
 * later minimization appends to it until the next call.
 *
 * @retval APO_STATUS_OK The output was selected.
 * @retval APO_STATUS_INVALID_ARGUMENT `minimizer` or its native object is
 * `NULL`, or `path` is empty.
 * @retval APO_STATUS_RUNTIME_ERROR The file could not be opened for writing,
 * in which case the output is standard output, or another unexpected C++
 * exception occurred.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_set_output_file(
    apo_cuda_minimizer *minimizer, const char *path);

/**
 * @brief Returns the initial step size.
 *
 * @param[out] step_size Non-`NULL` output receiving angstroms on success.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*step_size` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_step_size(
    double *step_size, const apo_cuda_minimizer *minimizer);

/**
 * @brief Returns the number of cycles between `MINI` tables.
 *
 * @param[out] print_frequency Non-`NULL` output receiving the number of
 * cycles on success.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*print_frequency` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_print_frequency(
    int *print_frequency, const apo_cuda_minimizer *minimizer);

/**
 * @brief Returns the energy tolerance.
 *
 * @param[out] tolerance Non-`NULL` output receiving kilocalories per mole on
 * success.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*tolerance` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_energy_tolerance(
    double *tolerance, const apo_cuda_minimizer *minimizer);

/**
 * @brief Returns the gradient tolerance.
 *
 * @param[out] tolerance Non-`NULL` output receiving kilocalories per mole per
 * angstrom on success.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*tolerance` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_gradient_tolerance(
    double *tolerance, const apo_cuda_minimizer *minimizer);

/**
 * @brief Returns the step tolerance.
 *
 * @param[out] tolerance Non-`NULL` output receiving angstroms on success.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*tolerance` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_step_tolerance(
    double *tolerance, const apo_cuda_minimizer *minimizer);

/**
 * @brief Returns the wall-clock time of the last completed minimization.
 *
 * @param[out] wall_time Non-`NULL` output receiving the seconds that the last
 * completed @ref apo_cuda_minimizer_minimize call took after its argument and
 * readiness checks, or zero before the first completed call.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*wall_time` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_minimization_wall_time(
    double *wall_time, const apo_cuda_minimizer *minimizer);

/**
 * @brief Returns the wall-clock time of every completed minimization.
 *
 * @param[out] wall_time Non-`NULL` output receiving the sum of the
 * minimization wall times of the completed calls, in seconds; a call that
 * fails adds nothing.
 * @param[in] minimizer Borrowed live base view.
 *
 * @retval APO_STATUS_OK `*wall_time` was written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`.
 * @retval APO_STATUS_RUNTIME_ERROR An unexpected C++ exception occurred.
 *
 * @post On failure, a valid output retains its previous contents.
 */
APOCHARMM_C_API apo_status apo_cuda_minimizer_get_total_minimization_wall_time(
    double *wall_time, const apo_cuda_minimizer *minimizer);

/**
 * @brief Minimizes the energy of the attached context.
 *
 * @param[out] exit_reason Non-`NULL` output receiving why the minimization
 * stopped.
 * @param[in] minimizer Borrowed live base view. The pointer may not be `NULL`.
 * @param[in] num_steps Positive maximum number of cycles.
 *
 * @retval APO_STATUS_OK The minimization finished and `*exit_reason` was
 * written.
 * @retval APO_STATUS_INVALID_ARGUMENT The view, native object, or output is
 * `NULL`, `num_steps` is not positive, or every atom is fixed.
 * @retval APO_STATUS_NOT_INITIALIZED No context is attached, or its force
 * manager is missing or not initialized.
 * @retval APO_STATUS_NOT_IMPLEMENTED The force manager is composite.
 * @retval APO_STATUS_CUDA_ERROR A kernel, transfer, force calculation, or
 * synchronization failed.
 * @retval APO_STATUS_RUNTIME_ERROR SHAKE did not converge, ABNR could not
 * diagonalize its second-derivative matrix, the output could not be written,
 * or another runtime failure occurred.
 *
 * @warning A minimization is not transactional. After a failure, the context
 * can hold the coordinates of a trial point.
 * @note On failure, diagnostic text is available through @ref apo_last_error.
 */
APOCHARMM_C_API apo_status
apo_cuda_minimizer_minimize(apo_minimization_exit_reason *exit_reason,
                            apo_cuda_minimizer *minimizer, const int num_steps);

#ifdef __cplusplus
}
#endif

#endif
