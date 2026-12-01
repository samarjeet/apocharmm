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
 * @brief Minimizes the energy by CHARMM's adopted basis Newton-Raphson
 * method, `MINI ABNR`.
 *
 * The method is CHARMM's `ABNER2` (`source/minmiz/abner.F90`) without its
 * `GOTO`s. It keeps the last five accepted points, CHARMM's `MINDIM`, and
 * estimates the second derivatives of the energy in the subspace that their
 * coordinate differences span from the changes of the gradient. That matrix
 * is diagonalized as CHARMM's `EIGRS` does it: Householder reduction to
 * tridiagonal form, implicit QL iterations, and back transformation. The
 * Newton-Raphson step in the subspace leaves out eigenvalues below 0.0005
 * times the largest one (`EIGRNG`), and a steepest-descent step of the current
 * step size along the residual gradient adds a new direction. A
 * Newton-Raphson step longer than one angstrom (`STPLIM`) is scaled to 0.99
 * angstroms. Without a usable subspace, or when its largest eigenvalue is not
 * positive, the step is a steepest-descent step.
 *
 * A trial point is accepted when its energy is at most 0.1 kcal/mol above
 * that of the current point (`STRICT`), and it becomes the current point.
 * Otherwise it is stored ahead of the first stored point of higher energy,
 * dropping the last one; CHARMM's rules can then halve the subspace or fall
 * back to a steepest-descent step. The step size changes with CHARMM's
 * factors after every evaluation, and it starts at ten times the step
 * tolerance when it is smaller than that, with CHARMM's `ABNER2>` message.
 *
 * After every trial evaluation, the tests below stop the minimization. When
 * several pass, the reported reason is the last one in this list, as in
 * CHARMM:
 *
 * 1. MinimizationExitReason::ITERATION_LIMIT when more than 100 evaluations
 *    (`TOLITR`) have passed since the last accepted point.
 * 2. MinimizationExitReason::ENERGY_TOLERANCE when the energy differs from
 *    that of the current point by at most the energy tolerance.
 * 3. MinimizationExitReason::STEP_TOLERANCE when the step length is at most
 *    the step tolerance.
 * 4. MinimizationExitReason::GRADIENT_TOLERANCE when the RMS gradient is at
 *    most the gradient tolerance.
 *
 * Unlike steepest descent, the tests accept equality, so a zero tolerance
 * stops on an exact tie. Otherwise the minimization stops with
 * MinimizationExitReason::STEP_LIMIT after `numSteps` trial evaluations, or
 * with MinimizationExitReason::STEP_SIZE_UNDERFLOW when a steepest-descent
 * step has zero length. The context ends at the current point, or at the last
 * trial point when its energy is lower.
 *
 * The settings that apoCHARMM does not expose keep CHARMM's defaults:
 * `MINDIM` 5 (at most the number of variables), `EIGRNG` 0.0005, `STPLIM`
 * 1.0, `STRICT` 0.1, `TOLITR` 100, `FMEM` 0, and `PSTRCT` 0, with which
 * CHARMM's variable test never stops a minimization. With holonomic
 * constraints, the current point supplies the constraint directions of each
 * trial point, as `ABNER2` passes it as the reference.
 *
 * With a nonzero print frequency, the output starts with CHARMM's `ABNER>`
 * request and settings and ends with its exit message. The `MINI` table of
 * cycle 0 shows a step size of zero, as CHARMM's does. The final `ABNR` table
 * shows the last evaluation and the step size after its last update.
 *
 * @see cuda_minimizers
 */
class CudaABNRMinimizer : public CudaMinimizer {
public:
  /**
   * @brief Constructs an unattached ABNR minimizer.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the CUDA
   * stream cannot be created.
   */
  CudaABNRMinimizer(void);

  /**
   * @brief Destroys the minimizer.
   */
  ~CudaABNRMinimizer(void) noexcept override = default;

protected:
  MinimizationExitReason minimizeImpl(std::ostream &output, const int numSteps,
                                      const int printFrequency) override;

private:
  /**
   * @brief Returns the sum of the products of the coordinates of two per-atom
   * vectors, CHARMM's `DOTVEC`, by a deterministic reduction.
   */
  double sumOfProducts(const double4 *a, const double4 *b);

  /**
   * @brief Copies the evaluated context coordinates and the projected gradient
   * into one stored point.
   */
  void storeEvaluation(const int slot);

private:
  /** @brief Stores the coordinates of the points (PARM). */
  CudaContainer<double4> m_Coordinates;

  /** @brief Stores the projected gradients of the points (GRAD). */
  CudaContainer<double4> m_Gradients;

  /** @brief Stores the coordinate differences to the current point (WRK2). */
  CudaContainer<double4> m_CoordinateDifferences;

  /** @brief Stores the gradient differences to the current point (WRK1). */
  CudaContainer<double4> m_GradientDifferences;

  /** @brief Stores the residual gradient (VRSDL). */
  CudaContainer<double4> m_Residual;

  /** @brief Stores the step (VWRK). */
  CudaContainer<double4> m_Step;

  /** @brief Stores the move in the subspace (XRED). */
  CudaContainer<double> m_Move;

  /** @brief Stores the block sums of the reductions. */
  CudaContainer<double> m_PartialSums;

  /** @brief Stores the results of the reductions. */
  CudaContainer<double> m_Sums;
};
