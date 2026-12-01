// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

/**
 * @file
 * @brief Declares apoCHARMM minimization exit reasons.
 */

#pragma once

/**
 * @brief Reports why a minimization stopped.
 *
 * Each concrete minimizer documents its tests and the order in which it
 * applies them.
 */
enum class MinimizationExitReason {
  /** The requested number of cycles was completed. */
  STEP_LIMIT,
  /** The RMS gradient fell within the gradient tolerance. */
  GRADIENT_TOLERANCE,
  /** The step fell within the step tolerance. */
  STEP_TOLERANCE,
  /** The energy change fell within the energy tolerance. */
  ENERGY_TOLERANCE,
  /** Too many evaluations passed without an accepted step. */
  ITERATION_LIMIT,
  /** A steepest-descent step had zero length. */
  STEP_SIZE_UNDERFLOW
};
