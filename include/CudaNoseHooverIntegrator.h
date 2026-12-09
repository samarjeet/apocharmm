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

#include "CudaLeapFrogIntegrator.h"

#include "CudaContainer.h"
#include "CudaNoseHooverThermostat.h"

#include <filesystem>
#include <string>
#include <vector_types.h>

/**
 * @brief Propagates constant-temperature dynamics with a Nose-Hoover heat bath.
 *
 * A step starts by correcting, with the heat bath's friction, the leapfrog
 * displacement that the step before it computed,
 * `u = u_leapfrog - dt^2 zeta v`, where `zeta` is the velocity of the bath's
 * extended variable and `v` the on-step velocity, and the corrected
 * displacement moves the atoms. The correction depends on the velocity it
 * produces, so a predictor-corrector loop repeats the bath update and the
 * correction a configurable number of times. The first pass uses the
 * velocities of the uncorrected displacement, whose kinetic energies are also
 * the ones the step before reported. The step then evaluates the forces and
 * computes the next leapfrog displacement.
 *
 * After the correction, a step computes the energies of the extended system:
 * the potential energy of the bath, `2 K_ref` times the position of the
 * extended variable, where `K_ref` is the reference kinetic energy, and the
 * conserved total energy, the potential energy and the corrected on-step
 * kinetic energy of the atoms at the coordinates the correction starts from,
 * plus the potential and kinetic energies of the bath. It then advances the
 * position of the extended variable.
 *
 * The coupling mass defaults to 100 kcal/mol times AKMA time squared;
 * `estimateThermostatMass()` gives another commonly used value, and zero
 * turns the coupling off. The bath starts at rest at every initialization
 * and every center-of-mass step.
 *
 * @warning Treat the class as non-copyable. Its base owns a CUDA stream whose
 * implicit copy semantics are unsafe.
 * @see cuda_integrators
 */
class CudaNoseHooverIntegrator : public CudaLeapFrogIntegrator {
public:
  /**
   * @brief Constructs an unattached Nose-Hoover integrator.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `timeStep` is non-finite or not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream or
   * state allocation fails.
   * @throws std::bad_alloc If host or stream-owner allocation fails.
   *
   * @post The coupling mass is 100, the heat-bath state is zero, and the
   * predictor-corrector count is three.
   */
  CudaNoseHooverIntegrator(const double timeStep);

public:
  /**
   * @brief Sets the scalar Nose-Hoover coupling mass.
   *
   * @param[in] mass Finite non-negative coupling mass `Q`; zero turns the
   * temperature coupling off.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `mass` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatMass(const double mass);

  /**
   * @brief Sets the position of the extended variable.
   *
   * @param[in] position Finite dimensionless position.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatPosition(const double position);

  /**
   * @brief Sets the current velocity of the extended variable.
   *
   * @param[in] velocity Finite velocity in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatVelocity(const double velocity);

  /**
   * @brief Sets the previous velocity of the extended variable.
   *
   * @param[in] velocityOld Finite velocity in inverse
   * AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatVelocityOld(const double velocityOld);

  /**
   * @brief Sets the current velocity change of the extended variable.
   *
   * Despite the name, the value is the change of the bath velocity over one
   * step rather than a force.
   *
   * @param[in] force Finite change in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatForce(const double force);

  /**
   * @brief Sets the previous velocity change of the extended variable.
   *
   * @param[in] forceOld Finite change in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatForceOld(const double forceOld);

  /**
   * @brief Sets the number of Nose-Hoover predictor-corrector iterations.
   *
   * @param[in] maxPredictorCorrectorIterations Positive, dimensionless
   * iteration count.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `maxPredictorCorrectorIterations` is not positive.
   */
  void
  setMaxPredictorCorrectorIterations(const int maxPredictorCorrectorIterations);

public:
  /**
   * @brief Returns the name of the integrator's class.
   *
   * @return `"CudaNoseHooverIntegrator"`.
   */
  const char *getIntegratorName(void) const override;

  /**
   * @brief Returns the scalar coupling-mass container.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatMass(void) const;

  /**
   * @brief Returns the position of the extended variable.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatPosition(void) const;

  /**
   * @brief Returns the current velocity of the extended variable.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatVelocity(void) const;

  /**
   * @brief Returns the previous velocity of the extended variable.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatVelocityOld(void) const;

  /**
   * @brief Returns the current velocity change of the extended variable.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatForce(void) const;

  /**
   * @brief Returns the previous velocity change of the extended variable.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatForceOld(void) const;

  /**
   * @brief Returns the predictor-corrector iteration count.
   *
   * @return A positive dimensionless iteration count.
   */
  int getMaxPredictorCorrectorIterations(void) const;

  /**
   * @brief Returns the conserved energy of the extended system.
   *
   * @return The potential and corrected on-step kinetic energies of the atoms
   * plus the potential and kinetic energies of the heat bath, in kcal/mol, at
   * the coordinates that the latest correction started from. The correction
   * at the start of a step computes it when the step before computed the
   * energies; zero before such a step.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getCrystalTotalEnergy(void) const;

  /**
   * @brief Returns the potential energy of the heat bath.
   *
   * @return `2 K_ref` times the position of the extended variable at the
   * latest step, in kcal/mol, where `K_ref` is the reference kinetic energy.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getCrystalPotentialEnergy(void) const;

  /**
   * @brief Estimates a commonly used coupling mass.
   *
   * @return `0.2` times the sum of the context atom masses.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no context is attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the masses
   * cannot be copied to the host.
   */
  double estimateThermostatMass(void) const;

protected:
  /**
   * @brief Puts the heat bath at rest, then initializes the leapfrog state.
   */
  void initializeImpl(void) override;

  /** @brief Executes one synchronized Nose-Hoover propagation step. */
  void propagateOneStepImpl(void) override;

  /**
   * @brief Sizes the predicted displacements and the leapfrog arrays.
   *
   * @param[in] numAtoms Non-negative number of context atoms.
   */
  void resizeAtomArrays(const int numAtoms) override;

  /**
   * @brief Removes the center-of-mass motion of the displacements and puts
   * the heat bath at rest.
   */
  void removeCenterOfMassMotion(void) override;

  /**
   * @brief Returns the integrator name recorded in apoCHARMM restart files.
   *
   * @return `NOSE_HOOVER`.
   */
  std::string getRestartKind(void) const override;

  /**
   * @brief Rejects restart files with piston displacements.
   *
   * @param[in] snapshot Parsed restart file.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the snapshot carries piston displacements.
   */
  void
  validateRestartSnapshot(const apo::RestartSnapshot &snapshot) const override;

  /**
   * @brief Installs the file's heat-bath position, velocity, and velocity
   * change.
   *
   * @param[in] snapshot Parsed restart file.
   */
  void
  restoreRestartExtendedState(const apo::RestartSnapshot &snapshot) override;

protected:
  /** @brief Holds the state and kernels of the heat bath. */
  CudaNoseHooverThermostat m_NoseHooverThermostat;

  /** @brief Stores one predicted `double4` displacement per context atom. */
  CudaContainer<double4> m_CoordsDeltaPredicted;

  /**
   * @brief Stores the four kinetic-energy estimates of the corrector passes
   * and the final pass, in the order of
   * @ref CudaIntegrator::m_KineticEnergyEstimators.
   */
  CudaContainer<double> m_KineticEnergyEstimatorsPredicted;

  /**
   * @brief Stores the conserved energy of the extended system and the
   * potential energy of the heat bath, in kcal/mol.
   */
  CudaContainer<double> m_CrystalEnergies;

  /** @brief Stores the positive predictor-corrector iteration count. */
  int m_MaxPredictorCorrectorIterations;
};
