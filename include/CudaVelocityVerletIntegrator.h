// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II, Samarjeet Prasad
//
// ENDLICENSE

#pragma once

#include "CudaIntegrator.h"

#include "CudaContainer.h"

#include <filesystem>
#include <vector_types.h>

/**
 * @brief Propagates constant-energy dynamics with the velocity Verlet
 * integrator.
 *
 * A step from `x(n)` kicks the velocities by half a step,
 * `v(n+1/2) = v(n) - (dt/2) g(n) / m`, where `g` is the energy gradient,
 * moves the coordinates by `dt v(n+1/2)`, applies the holonomic constraints
 * to the new coordinates, and recomputes `v(n+1/2)` from the constrained
 * displacement. It then evaluates the forces at `x(n+1)`, kicks the
 * velocities by the second half step,
 * `v(n+1) = v(n+1/2) - (dt/2) g(n+1) / m`, and, with holonomic constraints,
 * removes the components of `v(n+1)` along the constraints, the velocity
 * stage of the RATTLE algorithm: the velocities of each constrained group
 * change along its bonds, in proportion to the inverse masses, until no bond
 * length changes. The coordinates of later steps stay the same, up to the
 * tolerance of the coordinate constraints, because each step's constraints
 * remove those components from its displacement anyway. CHARMM's original
 * velocity Verlet integrator leaves this stage out. Every quantity a step
 * reports belongs to `x(n+1)` and `v(n+1)`.
 *
 * **Start-up.** Initialization follows CHARMM's velocity Verlet start, which
 * is unusual. Without holonomic constraints, it evaluates the forces at the
 * starting coordinates and kicks the velocities by half a step, as if they
 * were the velocities half a step before the coordinates. With constraints,
 * it constrains the starting coordinates and takes one constrained step to
 * `x(1)` and `v(1)`, which the step counter does not count. Every run start
 * also removes the velocity components along the constraints, which changes
 * only velocities that no step produced, such as loaded ones.
 *
 * **Forces.** The first kick of a step uses the forces of the coordinates the
 * step starts from, which the step before it evaluated. A run start evaluates
 * them again, because the coordinates may have changed since the last step.
 *
 * **Temperature.** Element 0 of the kinetic-energy estimates, the three-point
 * estimator, is the mean of the kinetic energies of `v(n+1/2)`, `v(n+1)`, and
 * the next half-step velocity `v(n+3/2) = v(n+1) - (dt/2) g(n+1) / m`, whose
 * components along the holonomic constraints are removed like those of
 * `v(n+1)`; elements 1 to 3 are those three kinetic energies in the order
 * on-step, earlier, later. A run start rebuilds the earlier half-step
 * velocity the same way, with the half kick reversed, because its velocities
 * need not belong to the latest displacement. The high-frequency terms use the
 * same formulas as the leapfrog integrators, which keep each later half-step
 * kinetic energy for the step after it.
 *
 * **Pressure.** A step that computes the pressure uses the kinetic tensor of
 * the on-step velocities, the force virial at `x(n+1)`, and, with holonomic
 * constraints, the virial at `x(n+1)` of the forces of the step's velocity
 * constraints, each atom's mass times the change they make to its on-step
 * velocity, over half a step. Both velocities are rebuilt from the step's
 * displacement and the forces, so a run start whose velocities came from a
 * file still gets the forces of the step that ended at its coordinates. CHARMM
 * leaves the constraint virial out of its velocity Verlet pressure; apoCHARMM
 * includes it, as its leapfrog integrators do.
 *
 * **Restart.** Restart files use CHARMM's velocity Verlet layout: the
 * current coordinates, the on-step velocities, and the coordinates before the
 * last step. A load takes the coordinates and the velocities, also from a
 * CHARMM file in the leapfrog layout, whose on-step velocities `v` and
 * displacement to the next coordinates `u` give the displacement into the
 * current ones, `2 dt v - u` as for constant-energy leapfrog dynamics; a file
 * that another apoCHARMM integrator wrote is rejected.
 *
 * Fixed atoms do not move: their forces and velocities are zero. A
 * center-of-mass step subtracts the mass-weighted mean velocity along the
 * removed motions.
 *
 * @see cuda_integrators
 */
class CudaVelocityVerletIntegrator : public CudaIntegrator {
public:
  /**
   * @brief Constructs an unattached velocity Verlet integrator.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `timeStep` is non-finite or not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream or
   * statistics allocation fails.
   * @throws std::bad_alloc If host or stream-owner allocation fails.
   */
  CudaVelocityVerletIntegrator(const double timeStep);

public:
  /**
   * @brief Returns the name of the integrator's class.
   *
   * @return `"CudaVelocityVerletIntegrator"`.
   */
  const char *getIntegratorName(void) const override;

  /**
   * @brief Returns the displacements of the latest step.
   *
   * @return Borrowed const alias to one `double4` record per context atom
   * whose host values are refreshed from the device: the current coordinates
   * minus the coordinates before the latest step, after the constraints, in
   * angstroms; `w` has no meaning. Zero after a start-up without constraints.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double4> &getCoordsDelta(void) const;

protected:
  /** @brief Applies the start-up described in the class description. */
  void initializeImpl(void) override;

  /**
   * @brief Restores coordinates, velocities, and integrator state from a
   * restart file.
   *
   * @param[in] rstFilePath Borrowed restart-file path. The path is not
   * canonicalized or retained.
   */
  void initializeFromRestartFileImpl(
      const std::filesystem::path &rstFilePath) override;

  /** @brief Executes one synchronized velocity Verlet step. */
  void propagateOneStepImpl(void) override;

  /**
   * @brief Sizes the displacement and kicked-velocity arrays and the base
   * arrays.
   *
   * @param[in] numAtoms Non-negative number of context atoms.
   */
  void resizeAtomArrays(const int numAtoms) override;

  /**
   * @brief Removes the mass-weighted mean velocity along the removed motions.
   */
  void removeCenterOfMassMotion(void) override;

  /**
   * @brief Removes the velocity components along the holonomic constraints,
   * evaluates the forces at the starting coordinates, and, unless the run
   * continues earlier steps and no starting subscriber needs energies or the
   * pressure, computes the kinetic energies and the high-frequency terms of
   * the state the run starts from, and its pressure when asked.
   *
   * @param[in] energiesNeeded Whether a starting subscriber needs energies.
   * @param[in] pressureNeeded Whether a starting subscriber needs the
   * pressure.
   */
  void computeRunStartState(const bool energiesNeeded,
                            const bool pressureNeeded) override;

private:
  /**
   * @brief Moves the coordinates by `dt` times the velocities kicked by half a
   * step, and stores that displacement in @ref m_CoordsDelta.
   *
   * The velocities themselves do not change.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void updatePositions(void);

  /** @brief Applies the holonomic constraints to the moved coordinates. */
  void applyHolonomicConstraints(void);

  /**
   * @brief Recomputes the displacements from the moved coordinates, kicks
   * the half-step velocities by the second half step, and, with holonomic
   * constraints, removes the velocity components along them.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void updateVelocities(void);

  /**
   * @brief Computes the later half-step velocities and the four
   * kinetic-energy estimates.
   *
   * @param[in] atRunStart Whether the estimates describe the state a run
   * starts from. The earlier half-step velocity is then rebuilt with the half
   * kick reversed, and the work of the forces over one step is stored for the
   * high-frequency terms; otherwise it comes from the step's displacement.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void computeKineticEnergies(const bool atRunStart);

  /**
   * @brief Computes the pressure from the on-step velocities, the force
   * virial, and, with holonomic constraints, the virial of the forces of the
   * latest step's velocity constraints, rebuilt from its displacement.
   */
  void computePressure(void);

private:
  /**
   * @brief Stores the displacements of the latest step in angstroms.
   *
   * During a step it first holds the unconstrained displacements, then the
   * constrained ones.
   */
  CudaContainer<double4> m_CoordsDelta;

  /**
   * @brief Stores velocities kicked by half a step with the current forces
   * and freed of their components along the holonomic constraints, in
   * angstroms per AKMA time unit; `w` is the inverse mass.
   *
   * After the kinetic energies they are the later half-step velocities,
   * `v(n+3/2) = v(n+1) - (dt/2) g(n+1) / m`. After a pressure computation
   * with holonomic constraints they are the on-step velocities that the
   * latest step's displacement and the forces give,
   * `v(n+1) = v(n+1/2) - (dt/2) g(n+1) / m`.
   */
  CudaContainer<double4> m_KickedVelocities;
};
