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
#include <string>
#include <vector_types.h>

namespace apo {
struct RestartSnapshot;
}

/**
 * @brief Propagates constant-energy dynamics with the leapfrog integrator.
 *
 * A step first moves the atoms by the half-step displacement `u(n-1/2)` that
 * the step before it computed, to the coordinates `x(n)`, and evaluates the
 * forces there. It then computes the next half-step displacement
 * `u(n+1/2) = alpha u(n-1/2) - beta g(n) / m`, where `g` is the energy
 * gradient, applies the holonomic constraints to `x(n) + u(n+1/2)`, and
 * recomputes the displacement from the constrained coordinates. The on-step
 * velocity `v(n) = gamma (u(n+1/2) + u(n-1/2))` belongs to `x(n)`, so
 * everything a step reports belongs to the coordinates it ends with, and the
 * next step moves the atoms by `u(n+1/2)`. For constant-energy dynamics
 * `alpha = 1`, `beta = dt^2`, and `gamma = 1 / (2 dt)`; derived integrators
 * supply their own factors.
 *
 * **Start-up.** Initialization removes from the velocities the net motion
 * that the integrator removes, constrains the starting coordinates, and
 * builds the two displacements around them from a Taylor expansion of the
 * velocities and forces, to which Langevin dynamics first adds a draw of its
 * random forces. With holonomic constraints, both displacements are
 * constrained and the velocities are recomputed from them, so the starting
 * velocities satisfy the constraints, and the virial of the constraint forces
 * is kept for the pressure of the starting state. The first step moves the
 * atoms by the forward displacement.
 *
 * **Temperature.** Every step computes its kinetic energies after the
 * constraints and the on-step velocities, before the thermostat or barostat
 * correction of the new displacement, which the next step makes, and adds
 * them to the temperature averages and the high-frequency terms.
 *
 * **Pressure.** A step that computes the pressure uses the kinetic tensor of
 * its two half-step displacements, before that correction, the force virial
 * at `x(n)`, and the virial of the constraint forces. A run start reports the
 * state of the current coordinates from the two displacements around them.
 *
 * **Restart.** Restart files use CHARMM's leapfrog layout: the current
 * coordinates, the on-step velocities, and the displacement to the next
 * coordinates. A load rebuilds the displacement into the current coordinates
 * from the velocities and rejects a file in the velocity Verlet layout.
 *
 * **P21 symmetry.** Moving a molecule back into the primary cell of a P21
 * lattice also rotates it by 180 degrees about the x axis, so its
 * displacements are rotated with it.
 *
 * Fixed atoms do not move and their velocities stay zero.
 *
 * @see cuda_integrators
 */
class CudaLeapFrogIntegrator : public CudaIntegrator {
public:
  /**
   * @brief Constructs an unattached leapfrog integrator.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if `timeStep` is non-finite or not
   * positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream or
   * statistics allocation fails.
   * @throws std::bad_alloc If host or stream-owner allocation fails.
   */
  CudaLeapFrogIntegrator(const double timeStep);

public:
  /**
   * @brief Returns the name of the integrator's class.
   *
   * @return `"CudaLeapFrogIntegrator"`.
   */
  const char *getIntegratorName(void) const override;

  /**
   * @brief Returns the displacements to the next coordinates, which the next
   * step applies.
   *
   * @return Borrowed const alias to one `double4` record per context atom
   * whose host values are refreshed from the device. Components `x`, `y`, and
   * `z` are displacements in angstroms; `w` has no meaning.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double4> &getCoordsDelta(void) const;

  /**
   * @brief Returns the displacements into the current coordinates.
   *
   * @return Borrowed const alias to one `double4` record per context atom
   * whose host values are refreshed from the device. Components `x`, `y`, and
   * `z` are displacements in angstroms; `w` has no meaning.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double4> &getCoordsDeltaOld(void) const;

protected:
  /**
   * @brief Removes the net motion from the velocities, constrains the starting
   * coordinates, and builds the displacements around them.
   */
  void initializeImpl(void) override;

  /**
   * @brief Restores coordinates, velocities, displacements, and integrator
   * state from a restart file.
   *
   * @param[in] rstFilePath Borrowed restart-file path. The path is not
   * canonicalized or retained.
   */
  void initializeFromRestartFileImpl(
      const std::filesystem::path &rstFilePath) override;

  /** @brief Executes one synchronized leapfrog step. */
  void propagateOneStepImpl(void) override;

  /**
   * @brief Sizes the displacement arrays and the base arrays.
   *
   * @param[in] numAtoms Non-negative number of context atoms.
   */
  void resizeAtomArrays(const int numAtoms) override;

  /** @brief Zeroes the velocities and displacements of fixed atoms. */
  void zeroFixedAtomMotion(void) override;

  /**
   * @brief Removes the mass-weighted mean of the displacements into the
   * current coordinates along the removed motions.
   */
  void removeCenterOfMassMotion(void) override;

  /**
   * @brief Rotates the displacements of the molecules that P21 symmetry moves,
   * then rebuilds the neighbor list.
   */
  void resetNeighborList(void) override;

  /**
   * @brief Rebuilds only the start-up displacements from the context, so that
   * the thermostat, barostat, and random-number state of the derived
   * integrators continue.
   */
  void computeStartUpState(void) override;

  /**
   * @brief Computes the kinetic energies and the high-frequency terms of the
   * state a run starts from, and its energies and pressure when asked.
   *
   * A run that continues earlier steps computes nothing unless energies or
   * the pressure are asked for.
   *
   * @param[in] energiesNeeded Whether a starting subscriber needs energies.
   * @param[in] pressureNeeded Whether to compute the pressure of the starting
   * state.
   */
  void computeRunStartState(const bool energiesNeeded,
                            const bool pressureNeeded) override;

protected:
  /**
   * @brief Returns the factor `alpha` of the previous displacement in a step.
   *
   * @return One for constant-energy dynamics.
   */
  virtual double getDisplacementFactor(void) const;

  /**
   * @brief Returns the factor `beta` that turns a force divided by a mass into
   * a displacement.
   *
   * @return `dt^2` in AKMA time squared for constant-energy dynamics.
   */
  virtual double getForceFactor(void) const;

  /**
   * @brief Returns the factor `gamma` that turns the sum of two displacements
   * into an on-step velocity.
   *
   * @return `1 / (2 dt)` in inverse AKMA time for constant-energy dynamics.
   */
  virtual double getVelocityFactor(void) const;

  /**
   * @brief Returns the integrator name recorded in apoCHARMM restart files.
   *
   * @return `LEAPFROG`.
   */
  virtual std::string getRestartKind(void) const;

  /**
   * @brief Computes the step's unconstrained displacement to the next
   * coordinates and adds it to the coordinates, where the holonomic
   * constraints correct it.
   *
   * The base implementation applies the leapfrog update with the integrator's
   * factors. Fixed atoms do not move. `finishStep()` puts the coordinates
   * back.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  virtual void updatePositions(void);

  /**
   * @brief Adds the random forces of the start-up to the forces.
   *
   * Initialization calls it after it evaluates the forces at the starting
   * coordinates and before it builds the displacements from them. The base
   * implementation adds nothing.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  virtual void addStartUpRandomForces(void);

  /**
   * @brief Rejects restart state that this integrator cannot restore.
   *
   * The base implementation rejects piston displacements and Nose-Hoover
   * thermostat state.
   *
   * @param[in] snapshot Parsed restart file.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the snapshot carries state the integrator cannot restore.
   */
  virtual void
  validateRestartSnapshot(const apo::RestartSnapshot &snapshot) const;

  /**
   * @brief Restores random-number state from a restart file.
   *
   * The base implementation does nothing. It is called before any coordinate
   * is restored.
   *
   * @param[in] snapshot Parsed restart file.
   */
  virtual void restoreRestartRng(const apo::RestartSnapshot &snapshot);

  /**
   * @brief Restores thermostat and barostat state from a restart file.
   *
   * The base implementation does nothing. It is called last, after any
   * regeneration of the displacements.
   *
   * @param[in] snapshot Parsed restart file.
   */
  virtual void
  restoreRestartExtendedState(const apo::RestartSnapshot &snapshot);

protected:
  /**
   * @brief Starts a step by moving the atoms by @ref m_CoordsDelta, the
   * displacement that the step before it or the start-up computed.
   *
   * Saves the coordinates before the move in @ref CudaIntegrator::m_CoordsRef,
   * from which a Nose-Hoover or piston correction of the displacement moves the
   * atoms again.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void applyCoordsDelta(void);

  /**
   * @brief Prepares the force evaluation of a step at the coordinates that the
   * step has moved the atoms to.
   *
   * Makes the displacement that moved the atoms the one into the current
   * coordinates, updates the single-precision coordinates, updates the images
   * and the neighbor list when they are due, applies a center-of-mass step
   * when the completed-step count after the step selects it, and saves the
   * coordinates as the constraint reference.
   */
  void prepareStep(void);

  /**
   * @brief Evaluates the forces of the step, with the energies and the virial
   * when they are needed.
   *
   * @return Whether the step computes the pressure.
   */
  bool computeStepForces(void);

  /**
   * @brief Applies the holonomic constraints to the step's new coordinates.
   *
   * The constraints do not change the velocities, which a leapfrog step
   * computes from the constrained displacements.
   *
   * @param[in] computeVirial Whether to compute the virial of the constraint
   * forces from the unconstrained displacements in @ref m_CoordsDelta.
   */
  void applyHolonomicConstraints(const bool computeVirial);

  /**
   * @brief Sets displacements to the change from the reference coordinates.
   *
   * @param[out] coordsDelta Container that receives the coordinates minus
   * @ref CudaIntegrator::m_CoordsRef.
   */
  void updateCoordsDeltaAfterHolonomicConstraint(
      CudaContainer<double4> &coordsDelta);

  /**
   * @brief Computes the on-step velocities from the two latest displacements.
   */
  void computeOnStepVelocities(void);

  /**
   * @brief Computes the four kinetic-energy estimates of a pair of
   * half-step displacements and the on-step velocities.
   *
   * @param[out] kineticEnergyEstimators Four-element container that receives,
   * in kcal/mol, the three-point estimator, the on-step estimator, and the
   * kinetic energies of the earlier and the later displacements.
   * @param[in] coordsDelta Later half-step displacements.
   * @param[in] coordsDeltaOld Earlier half-step displacements.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void computeKineticEnergies(CudaContainer<double> &kineticEnergyEstimators,
                              const CudaContainer<double4> &coordsDelta,
                              const CudaContainer<double4> &coordsDeltaOld);

  /**
   * @brief Computes the step's pressure and adds it to the averages.
   *
   * The kinetic tensor uses @ref m_CoordsDeltaOld and @ref m_CoordsDelta.
   */
  void computeStepPressure(void);

  /**
   * @brief Finishes a step: puts the coordinates back to the ones the step
   * evaluated, which its reports describe, and synchronizes the stream. The
   * step's displacement stays in @ref m_CoordsDelta for the next step.
   */
  void finishStep(void);

protected:
  /** @brief Stores the displacements to the next coordinates in angstroms. */
  CudaContainer<double4> m_CoordsDelta;

  /** @brief Stores the displacements into the current coordinates. */
  CudaContainer<double4> m_CoordsDeltaOld;

  /**
   * @brief Records whether the displacements are the start-up ones.
   *
   * It is set by initialization and cleared by the first step and by a restart
   * load that keeps the file's displacements.
   */
  bool m_HasStartUpDisplacements;
};
