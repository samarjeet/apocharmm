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
 * The enumerators are the exits of CHARMM's minimizers. Each concrete minimizer
 * documents the order in which it tests them.
 */
enum class MinimizationExitReason {
  /** The requested number of cycles was completed (CHARMM's `NSTEP`). */
  STEP_LIMIT,
  /** The RMS gradient fell below the gradient tolerance (`TOLGRD`). */
  GRADIENT_TOLERANCE,
  /** The step size fell below the step tolerance (`TOLSTP`). */
  STEP_TOLERANCE,
  /** The energy changed by less than the energy tolerance (`TOLENR`). */
  ENERGY_TOLERANCE,
  /** Too many evaluations passed without an accepted step (`TOLITR`). */
  ITERATION_LIMIT,
  /** A steepest-descent step had zero length. */
  STEP_SIZE_UNDERFLOW
};
