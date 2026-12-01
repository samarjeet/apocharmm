// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#pragma once

#include "CudaContainer.h"
#include "CudaMinimizer.h"

#include <ostream>

/**
 * @brief Minimizes the energy by CHARMM's steepest descent, `MINI SD`.
 *
 * The method is CHARMM's `STEEP2` (`source/minmiz/steepd.F90`). Each cycle
 * evaluates the energy and then moves every free atom against its gradient by
 * `S = STEP / max(GRMS, 1e-10)` times the gradient, so that the RMS
 * displacement of a step is the current step size `STEP`. After each
 * evaluation the step size is halved, and multiplied by 2.4 when the energy
 * went down from the previous cycle; the first step is therefore half the
 * initial step size. The minimizer keeps the coordinates of the lowest energy
 * it has evaluated, and the context ends there.
 *
 * From cycle 1 on, the tests below stop the minimization. When several pass in
 * the same cycle, the reported reason is the last one in this list, as in
 * CHARMM:
 *
 * 1. MinimizationExitReason::STEP_TOLERANCE when the step size is below the
 *    step tolerance.
 * 2. MinimizationExitReason::GRADIENT_TOLERANCE when the RMS gradient is below
 *    the gradient tolerance.
 * 3. MinimizationExitReason::ENERGY_TOLERANCE when the energy changed by less
 *    than the energy tolerance since the previous cycle.
 * 4. MinimizationExitReason::STEP_LIMIT when the cycle count reaches the
 *    `numSteps` of `minimize()`.
 *
 * A call to `minimize(numSteps)` therefore evaluates the energy at most
 * `numSteps + 1` times. With holonomic constraints, each trial point supplies
 * its own constraint directions, as `STEEP2` passes it as the reference.
 *
 * With a nonzero print frequency, the output starts with CHARMM's `STEEPD>`
 * request and settings and ends with its exit message. The final `STPD` table
 * shows the cycle count, the last evaluation, and the step size after its last
 * update, as CHARMM's does; the last evaluation is not always the one of the
 * lowest energy.
 *
 * @see cuda_minimizers
 */
class CudaSteepestDescentMinimizer : public CudaMinimizer {
public:
  /**
   * @brief Constructs an unattached steepest-descent minimizer.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the CUDA
   * stream cannot be created.
   */
  CudaSteepestDescentMinimizer(void);

  /**
   * @brief Destroys the minimizer.
   */
  ~CudaSteepestDescentMinimizer(void) noexcept override = default;

protected:
  MinimizationExitReason minimizeImpl(std::ostream &output, const int numSteps,
                                      const int printFrequency) override;

private:
  /**
   * @brief Stores the trial point, the constraint reference of its
   * evaluation.
   */
  CudaContainer<double4> m_CoordsRef;

  /** @brief Stores the coordinates of the lowest energy evaluated so far. */
  CudaContainer<double4> m_BestCoords;
};
