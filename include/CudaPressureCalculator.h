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

#include <cuda_runtime.h>
#include <memory>
#include <vector_types.h>

/**
 * @brief Computes the internal pressure of a dynamics step and its averages.
 *
 * The pressure tensor is
 * `P = (K + W) / V`, converted to atmospheres, where `V` is the volume, `K`
 * the kinetic tensor, and `W` the internal virial: the force virial plus,
 * with holonomic constraints, the virial of the constraint forces. The
 * kinetic tensor of a leapfrog step averages the two half-step displacements
 * around the step, `K = 0.5 * sum_i m_i (u_i u_i + u'_i u'_i) / dt^2`;
 * that of a velocity Verlet step is the tensor of its on-step velocities.
 *
 * The calculator keeps the latest pressure until it is cleared, and running
 * averages of the pressures that `updateAverages()` adds. Its getters
 * return the device-side containers without transferring them; integrators
 * expose the values to users.
 *
 * Kernels and copies are ordered on the stream set by `setStream()`.
 *
 * @see cuda_integrators
 */
class CudaPressureCalculator {
public:
  /**
   * @brief Constructs a calculator with no pressure and empty averages.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the tensor
   * storage cannot be allocated or initialized.
   */
  CudaPressureCalculator(void);

public:
  /**
   * @brief Sets the stream that orders the calculator's work.
   *
   * @param[in] stream Shared owner of the stream; the calculator retains it.
   */
  void setStream(std::shared_ptr<cudaStream_t> stream);

  /**
   * @brief Sizes the reduction workspace for a number of atoms.
   *
   * @param[in] numAtoms Non-negative number of atoms of the next
   * calculations.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `numAtoms` is negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * workspace cannot be allocated.
   */
  void setNumAtoms(const int numAtoms);

  /**
   * @brief Forgets the latest pressure.
   *
   * @post `hasPressure()` is `false`. The averages are unchanged.
   */
  void clearPressure(void);

  /**
   * @brief Empties the running averages.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * averages cannot be zeroed on the device.
   *
   * @post `getAverageWindowSize()` is zero and both averages are zero.
   */
  void resetAverages(void);

public:
  /**
   * @brief Reports whether a pressure was computed since the last clear.
   *
   * @return `true` after `computePressure()`, until `clearPressure()`.
   */
  bool hasPressure(void) const;

  /**
   * @brief Returns the number of pressures in the running averages.
   *
   * @return A non-negative count.
   */
  int getAverageWindowSize(void) const;

  /**
   * @brief Returns the virial of the latest holonomic-constraint forces.
   *
   * @return Nine row-major values in kcal/mol.
   */
  const CudaContainer<double> &getHolonomicConstraintVirial(void) const;

  /**
   * @brief Returns the latest kinetic tensor.
   *
   * @return Nine row-major values in kcal/mol.
   */
  const CudaContainer<double> &getKineticPressureTensor(void) const;

  /**
   * @brief Returns the internal virial of the latest pressure.
   *
   * @return Nine row-major values in kcal/mol: the force virial plus the
   * holonomic-constraint virial when the pressure included it.
   */
  const CudaContainer<double> &getInternalVirial(void) const;

  /**
   * @brief Returns the latest pressure tensor.
   *
   * @return Nine row-major values in atmospheres.
   */
  const CudaContainer<double> &getPressureTensor(void) const;

  /**
   * @brief Returns the latest scalar pressure.
   *
   * @return One value in atmospheres: a third of the tensor's trace.
   */
  const CudaContainer<double> &getPressureScalar(void) const;

  /**
   * @brief Returns the running-average pressure tensor.
   *
   * @return Nine row-major values in atmospheres.
   */
  const CudaContainer<double> &getAveragePressureTensor(void) const;

  /**
   * @brief Returns the running-average scalar pressure.
   *
   * @return One value in atmospheres.
   */
  const CudaContainer<double> &getAveragePressureScalar(void) const;

public:
  /**
   * @brief Computes the virial of the constraint forces of a step.
   *
   * The constraint force on atom `i` is
   * `m_i (x_i - r_i - u_i) / beta`, where `x_i` is the constrained
   * position, `r_i` the position the constraints start from, `u_i` the
   * displacement the step took before the constraints, and `beta` the step's
   * force factor. The virial sums `r_i f_i`.
   *
   * @param[in] coordsRef Positions the constraints start from, in angstroms.
   * @param[in] coordsCharges Constrained positions, in angstroms.
   * @param[in] coordsDelta Unconstrained displacements of the step.
   * @param[in] velMass Records whose `w` component is the inverse mass.
   * @param[in] forceFactor Positive factor that turns a force divided by a
   * mass into a displacement, in AKMA time squared.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void
  computeHolonomicConstraintVirial(const CudaContainer<double4> &coordsRef,
                                   const CudaContainer<double4> &coordsCharges,
                                   const CudaContainer<double4> &coordsDelta,
                                   const CudaContainer<double4> &velMass,
                                   const double forceFactor);

  /**
   * @brief Computes the constraint virial implied by two displacements.
   *
   * The constraint force on atom `i` is proportional to the difference
   * between the later displacement and the one an unconstrained step would
   * take from the
   * earlier displacement with the forces at the current positions,
   * `m_i (u_i - (alpha u'_i - beta g_i / m_i)) / beta`, where `g_i` is the
   * energy gradient, `alpha` the displacement factor, and `beta` the force
   * factor. The virial sums `x_i f_i` over the current positions `x_i`. This
   * gives the constraint virial of a state that no step has produced yet,
   * such as the start of a run. Velocity Verlet passes the on-step velocities
   * that its step's displacement and the forces give after the velocity
   * constraints as `u`, the displacement as `u'`, `alpha = 1 / dt`, and
   * `beta = dt / 2`, which gives the forces of those constraints.
   *
   * @param[in] coordsCharges Current positions, in angstroms.
   * @param[in] coordsDelta Later half-step displacements, or velocity Verlet's
   * constrained on-step velocities.
   * @param[in] coordsDeltaOld Earlier half-step displacements.
   * @param[in] velMass Records whose `w` component is the inverse mass.
   * @param[in] forces Device energy gradients in kcal/(mol angstrom), stored
   * component-major with `forceStride` values per component.
   * @param[in] forceStride Number of values between the force components.
   * @param[in] displacementFactor Factor of the earlier displacement in a
   * step, or the inverse time step that turns it into a velocity.
   * @param[in] forceFactor Positive factor that turns a force divided by a
   * mass into a displacement, in AKMA time squared, or into a velocity, in
   * AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void computeHolonomicConstraintResidualVirial(
      const CudaContainer<double4> &coordsCharges,
      const CudaContainer<double4> &coordsDelta,
      const CudaContainer<double4> &coordsDeltaOld,
      const CudaContainer<double4> &velMass, const double *forces,
      const int forceStride, const double displacementFactor,
      const double forceFactor);

  /**
   * @brief Computes the kinetic tensor of two velocity fields given as
   * displacements over a time.
   *
   * The tensor is `K = 0.5 * sum_i m_i (u_i u_i + u'_i u'_i) / t^2`. A
   * leapfrog step passes its two half-step displacements and the time step,
   * which averages the half-step tensors instead of using the on-step
   * velocity, the leapfrog estimator of CHARMM's `PRSINT`. A velocity Verlet
   * step passes its on-step velocities as both fields and a time of one,
   * which gives the tensor of the on-step velocities.
   *
   * @param[in] coordsDelta Displacements of the first field, such as the
   * half-step displacements after the step's positions.
   * @param[in] coordsDeltaOld Displacements of the second field, such as the
   * half-step displacements before them.
   * @param[in] velMass Records whose `w` component is the inverse mass.
   * @param[in] timeStep Positive time over which the fields move, in AKMA
   * time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void
  computeKineticPressureTensor(const CudaContainer<double4> &coordsDelta,
                               const CudaContainer<double4> &coordsDeltaOld,
                               const CudaContainer<double4> &velMass,
                               const double timeStep);

  /**
   * @brief Computes the pressure from the kinetic tensor and the virials.
   *
   * @param[in] forceVirial Container whose device values are the force
   * virial in kcal/mol.
   * @param[in] volume Positive volume in cubic angstroms.
   * @param[in] includeHolonomicConstraintVirial Whether the internal virial
   * includes the latest holonomic-constraint virial.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   *
   * @post `hasPressure()` is `true`.
   */
  void computePressure(const CudaContainer<double> &forceVirial,
                       const double volume,
                       const bool includeHolonomicConstraintVirial);

  /**
   * @brief Adds the latest pressure to the running averages.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   *
   * @pre `hasPressure()` is `true`.
   */
  void updateAverages(void);

private:
  /** @brief Stores the latest holonomic-constraint virial in kcal/mol. */
  CudaContainer<double> m_HolonomicConstraintVirial;

  /** @brief Stores the latest kinetic tensor in kcal/mol. */
  CudaContainer<double> m_KineticPressureTensor;

  /** @brief Stores the internal virial of the latest pressure in kcal/mol. */
  CudaContainer<double> m_InternalVirial;

  /** @brief Stores the latest pressure tensor in atmospheres. */
  CudaContainer<double> m_PressureTensor;

  /** @brief Stores the latest scalar pressure in atmospheres. */
  CudaContainer<double> m_PressureScalar;

  /** @brief Stores the running-average pressure tensor in atmospheres. */
  CudaContainer<double> m_AveragePressureTensor;

  /** @brief Stores the running-average scalar pressure in atmospheres. */
  CudaContainer<double> m_AveragePressureScalar;

  /**
   * @brief Stores component-major per-block sums of one tensor reduction.
   *
   * Component `c` of block `b` is at `c * numBlocks + b`.
   */
  CudaContainer<double> m_PressureReductionPartialSums;

  /** @brief Stores the number of atoms the workspace is sized for. */
  int m_NumAtoms;

  /** @brief Records whether a pressure was computed since the last clear. */
  bool m_HasPressure;

  /** @brief Stores the number of pressures in the running averages. */
  int m_AverageWindowSize;

  /** @brief Retains the stream that orders the calculator's work. */
  std::shared_ptr<cudaStream_t> m_Stream;
};
