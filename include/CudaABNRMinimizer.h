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
 * @brief Minimizes the energy by the adopted basis Newton-Raphson method.
 *
 * Besides the current point, the method stores up to five earlier points and
 * estimates the second derivatives of the energy in the subspace spanned by
 * their coordinate differences to the current point, from the changes of the
 * gradient. That matrix is diagonalized by Householder reduction to
 * tridiagonal form, implicit QL iterations, and back transformation. The
 * Newton-Raphson move in the subspace leaves out eigenvalues of at most
 * 0.0005 times the largest one. A steepest-descent part of the current step
 * size along the residual gradient, the gradient that the subspace move
 * leaves, adds a new direction. A combined step longer than one angstrom,
 * measured over all coordinates, is scaled to 0.99 angstroms. Without a
 * usable subspace, when its largest eigenvalue is not positive, or when the
 * combined step has zero length, the step is a plain steepest-descent step of
 * the step size.
 *
 * A trial point is accepted when its energy is at most 0.1 kcal/mol above
 * that of the current point. It then becomes the current point, and the old
 * current point goes to the front of the earlier points. A rejected trial
 * point goes ahead of the first earlier point of higher energy, or to the
 * end. Once five earlier points are stored, each new one pushes out the last,
 * and a rejected point no lower than all five is discarded instead.
 *
 * The step after an acceptance, and after a rejection while fewer than five
 * points are stored, is a Newton-Raphson step, subject to the fallbacks above.
 * With five points stored, the step after a rejection is of the same kind as
 * the rejected one, except that it is a steepest-descent step after the second
 * or a later rejection in a row and after a discarded point. A point discarded
 * after a Newton-Raphson step that directly followed an acceptance also halves
 * the subspace.
 *
 * After an accepted steepest-descent step, the step size is multiplied by
 * 1.2, and by a further 1.6 for each steepest-descent step rejected since the
 * last accepted steepest-descent step; after a rejected one, it is halved.
 * After an accepted Newton-Raphson step, it is multiplied by 1.5 when the new
 * gradient still has a positive component along the residual gradient, which
 * means that the energy would still fall along the steepest-descent part of
 * the step, and by 0.9 otherwise; after a rejected one, it is multiplied by
 * 0.8 when it exceeds half the step length. A step size below ten times the
 * step tolerance is raised to that at the start, with a message.
 *
 * After every trial evaluation, the tests below stop the minimization. When
 * several pass, the reported reason is the last one in this list:
 *
 * 1. MinimizationExitReason::ITERATION_LIMIT when more than 100 evaluations
 *    have passed since the last accepted point.
 * 2. MinimizationExitReason::ENERGY_TOLERANCE when the energy differs from
 *    that of the current point by at most the energy tolerance.
 * 3. MinimizationExitReason::STEP_TOLERANCE when the step length is at most
 *    the step tolerance.
 * 4. MinimizationExitReason::GRADIENT_TOLERANCE when the RMS gradient is at
 *    most the gradient tolerance.
 *
 * Unlike steepest descent, the tests accept equality, so a zero energy or
 * gradient tolerance stops on an exact tie; a zero step tolerance never stops
 * ABNR, because a step of zero length is never evaluated. Otherwise the
 * minimization stops with MinimizationExitReason::STEP_LIMIT after `numSteps`
 * trial evaluations, or with MinimizationExitReason::STEP_SIZE_UNDERFLOW when
 * a steepest-descent step has zero length. The context ends at the current
 * point, or at the last trial point when its energy is lower.
 *
 * The five points, the 0.0005 eigenvalue cut, the one-angstrom limit, the
 * 0.1 kcal/mol margin, and the 100-evaluation limit are the method's own
 * parameters, which apoCHARMM does not expose; no more earlier points are
 * stored than there are variables. The tolerance tests use the latest step
 * length and RMS gradient, without averaging. With holonomic constraints, the
 * current point supplies the constraint directions of each trial point.
 *
 * With a nonzero print frequency, the output starts with the `ABNER>` request
 * and settings, and an exit message comes before the final table. The `MINI`
 * table of cycle 0 shows a step size of zero. The final `ABNR` table, written
 * in every case, shows the last evaluation and the step size after its last
 * update.
 *
 * The parameter values, the step-size factors, the order of the tests, and the
 * output text reproduce CHARMM's ABNR.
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
   * @brief Returns the dot product of two per-atom vectors (DOTVEC), by a
   * deterministic reduction.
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
