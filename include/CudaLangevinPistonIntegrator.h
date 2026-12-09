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

#include "Crystal.h"
#include "CudaContainer.h"
#include "CudaLangevinPistonBarostat.h"
#include "CudaNoseHooverThermostat.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <vector_types.h>

/**
 * @brief Propagates pressure-controlled dynamics with a Langevin piston.
 *
 * The integrator runs a predictor-corrector pressure loop with optional
 * Nose-Hoover temperature coupling, which is off by default. Its
 * @ref CudaLangevinPistonBarostat holds the one to three crystal degrees of
 * freedom and one Philox RNG state per degree of freedom. The piston masses
 * are zero until `setPistonMass()` sets them, which keeps the box at its
 * starting size. The integrator computes the pressure in every step and at
 * every run start that has none. A step's pressure, from its two half-step
 * displacements before the piston corrects the new one, is the pressure the
 * integrator reports and averages; the temperature it reports also comes
 * from the uncorrected displacement. That pressure, or the run start's for
 * the first step, drives the piston at the start of the next step, which
 * corrects the displacement, moves the atoms by it, and scales the box
 * before it evaluates the forces.
 *
 * After the correction, and before the box changes, a step computes the
 * energies of the extended system: the potential energy of the piston, the
 * reference pressure times the volume minus the target surface tension times
 * the area of the cell, plus the potential energy of the heat bath, `2 K_ref`
 * times its position; the temperature of the piston's kinetic energy; and the
 * conserved total energy, the potential energy and the corrected on-step
 * kinetic energy of the atoms at the coordinates the correction starts from,
 * plus the potential and kinetic energies of the piston and the bath.
 * Without the heat bath, the total also has a high-frequency correction from
 * the kinetic energies of the atoms and the piston at the half steps around
 * those coordinates and the potential energies of those coordinates and of
 * the ones before them.
 *
 * Select a supported @ref CRYSTAL on @ref CharmmContext before attaching it.
 * Attachment derives and allocates piston state from the context crystal.
 * Configure custom Langevin-piston masses and friction after attachment. Change
 * context symmetry only between completed propagation calls, then call
 * initialize() before accessing piston state or continuing dynamics. State
 * getters/setters, restart loading, and propagation reject a stale layout with
 * NotInitialized; getCrystalType() still reports the context selection.
 * Previously borrowed container aliases must not be used across this
 * transition.
 *
 * Fixed atoms are rejected: the piston rescales every coordinate. A step
 * whose piston produces a non-finite or non-positive box throws and reports
 * the step, the box, the box the step started from, and the pressure.
 *
 * @warning Treat the class as non-copyable. Its barostat owns a raw device
 * RNG-state allocation, in addition to the base CUDA stream.
 * @see cuda_integrators
 */
class CudaLangevinPistonIntegrator : public CudaLeapFrogIntegrator {
public:
  /**
   * @brief Constructs an unattached Langevin-piston integrator.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `timeStep` is non-finite or not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream or
   * state allocation fails.
   * @throws std::bad_alloc If host or stream-owner allocation fails.
   * @throws std::system_error If the platform random source used for the
   * initial seed fails.
   *
   * @post Nose-Hoover temperature coupling is disabled, its coupling mass is
   * 100, the reference pressure is the 3-by-3 identity tensor in atmospheres,
   * the surface tension is zero with two surfaces, no context is attached, and
   * the maximum predictor-corrector count is three.
   */
  CudaLangevinPistonIntegrator(const double timeStep);

public:
  /**
   * @brief Sets the reference temperature and updates the piston's random
   * forces.
   *
   * @param[in] referenceTemperature Finite non-negative temperature in kelvin.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `referenceTemperature` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if updated
   * stochastic factors cannot be transferred.
   *
   * @post When a crystal has been selected, piston-friction factors are
   * recomputed using the new temperature.
   */
  void setReferenceTemperature(const double referenceTemperature) override;

  /**
   * @brief Enables or disables Nose-Hoover temperature coupling.
   *
   * @param[in] usingNoseHooverThermostat `true` includes the Nose-Hoover
   * extended variable in predictor-corrector updates; `false`, the default,
   * omits it and leaves its state unchanged.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  void useNoseHooverThermostat(const bool usingNoseHooverThermostat);

  /**
   * @brief Sets the scalar Nose-Hoover coupling mass.
   *
   * @param[in] mass Finite non-negative coupling mass `Q`; zero turns the
   * coupling off, also while Nose-Hoover temperature coupling is enabled.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the scalar
   * cannot be copied to device storage.
   */
  void setThermostatMass(const double mass);

  /**
   * @brief Sets the position of the Nose-Hoover extended variable.
   *
   * @param[in] position Finite dimensionless position.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * update fails.
   */
  void setThermostatPosition(const double position);

  /**
   * @brief Sets the current velocity of the Nose-Hoover extended variable.
   *
   * @param[in] velocity Finite velocity in inverse AKMA time.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * update fails.
   */
  void setThermostatVelocity(const double velocity);

  /**
   * @brief Sets the previous velocity of the Nose-Hoover extended variable.
   *
   * @param[in] velocityOld Finite velocity in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * update fails.
   */
  void setThermostatVelocityOld(const double velocityOld);

  /**
   * @brief Sets the current velocity change of the Nose-Hoover extended
   * variable.
   *
   * @param[in] force Finite change in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * update fails.
   *
   * @note The value is a velocity change despite the historical "force" name.
   */
  void setThermostatForce(const double force);

  /**
   * @brief Sets the previous velocity change of the Nose-Hoover extended
   * variable.
   *
   * @param[in] forceOld Finite change in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * update fails.
   */
  void setThermostatForceOld(const double forceOld);

  /**
   * @brief Sets the number of piston predictor-corrector iterations.
   *
   * @param[in] maxPredictorCorrectorIterations Positive dimensionless
   * iteration count.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the value is not positive.
   *
   * @note One propagated step advances the recorded piston RNG sequence
   * position once per configured iteration.
   */
  void
  setMaxPredictorCorrectorIterations(const int maxPredictorCorrectorIterations);

  /**
   * @brief Sets the reference pressure tensor.
   *
   * @param[in] referencePressureTensor Borrowed vector containing exactly nine
   * finite row-major values in atmospheres, ordered `xx`, `xy`, `xz`, `yx`,
   * `yy`, `yz`, `zx`, `zy`, `zz`. Values are copied.
   *
   * @throws ApoCharmmError With code
   * `ApoCharmmErrorCode::InvalidArgument` if the vector does not contain
   * exactly nine values or any value is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copied
   * tensor cannot be transferred to device storage.
   */
  void setReferencePressureTensor(
      const std::vector<double> &referencePressureTensor);

  /**
   * @brief Enables or disables the constant-surface-tension branch.
   *
   * With the branch on, every step first sets the `xx` and `yy` reference
   * pressures to the `zz` reference pressure minus the target surface tension
   * over the box height, and the piston then keeps the target tension. The
   * target is `setSurfaceTension()` times `setNumSurfaces()`.
   *
   * @param[in] usingConstantSurfaceTension `true` enables the branch and
   * `false` disables it.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  void useConstantSurfaceTension(const bool usingConstantSurfaceTension);

  /**
   * @brief Sets the surface tension of one interface.
   *
   * @param[in] surfaceTension Finite surface tension in dyne per centimeter;
   * zero by default.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `surfaceTension` is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  void setSurfaceTension(const double surfaceTension);

  /**
   * @brief Sets the number of interfaces in the cell.
   *
   * @param[in] numSurfaces Positive number of surfaces; two by default, the
   * two leaflets of a membrane in a periodic cell.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `numSurfaces` is not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  void setNumSurfaces(const int numSurfaces);

  /**
   * @brief Sets the Langevin-piston masses.
   *
   * Each value is a mass per Cartesian axis: the mass of a degree of freedom
   * is three times its value for a cubic cell, twice the first value and once
   * the second for a tetragonal cell, and its value for an orthorhombic cell.
   * The masses are zero until this call, which keeps the box at its starting
   * size.
   *
   * @param[in] mass Borrowed values copied in crystal-degree-of-freedom order:
   * one finite non-negative mass in atomic mass units per degree of freedom,
   * one for a cubic, two for a tetragonal, and three for an orthorhombic cell.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context with a supported crystal type has been attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the length is wrong or a value is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if masses,
   * inverse masses, or derived friction factors cannot be transferred.
   *
   * @post A zero mass stores an inverse mass of zero: the pressure and the
   * random forces no longer act on that degree of freedom, and a displacement
   * it already has shrinks by the friction factor every step or, without
   * friction, keeps moving the box at a constant rate.
   */
  void setPistonMass(const std::vector<double> &mass);

  /**
   * @brief Sets the Langevin-piston RNG seed.
   *
   * @param[in] seed Dimensionless 64-bit seed.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if an attached
   * context requires RNG allocation or initialization and CUDA work fails.
   *
   * @post The existing sequence position is preserved.
   */
  void setPistonRngSeed(const std::uint64_t seed);

  /**
   * @brief Sets the piston RNG sequence position.
   *
   * @param[in] rngSequencePos Dimensionless Philox sequence position.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if an attached
   * context requires RNG allocation or initialization and CUDA work fails.
   */
  void setRngSequencePos(const unsigned long long int rngSequencePos);

  /**
   * @brief Restores serialized piston RNG states.
   *
   * @param[in] rngStateString Borrowed opaque string produced by
   * `getRngStates()`.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context with a supported crystal type has been attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the decoded state count does not equal the active piston degree-of-freedom
   * count.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the
   * string cannot be decoded.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if device
   * allocation or transfer fails.
   */
  void setRngStates(const std::string &rngStateString);

  /**
   * @brief Sets the Langevin-piston friction coefficient.
   *
   * @param[in] pgamma Finite non-negative friction in inverse picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context with a supported crystal type has been attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `pgamma` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stochastic
   * forcing factors cannot be transferred to device storage.
   */
  void setPistonFriction(const double pgamma);

public:
  /**
   * @brief Returns the name of the integrator's class.
   *
   * @return `"CudaLangevinPistonIntegrator"`.
   */
  const char *getIntegratorName(void) const override;

  /**
   * @brief Reports whether Nose-Hoover temperature coupling is enabled.
   *
   * @return `true` when the predictor-corrector updates include the heat bath.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  bool usingNoseHooverThermostat(void) const;

  /**
   * @brief Returns the scalar Nose-Hoover coupling-mass container.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatMass(void) const;

  /**
   * @brief Returns the position of the Nose-Hoover extended variable.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatPosition(void) const;

  /**
   * @brief Returns the current Nose-Hoover velocity container.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatVelocity(void) const;

  /**
   * @brief Returns the previous Nose-Hoover velocity container.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatVelocityOld(void) const;

  /**
   * @brief Returns the current Nose-Hoover velocity-change container.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatForce(void) const;

  /**
   * @brief Returns the previous Nose-Hoover velocity-change container.
   *
   * @return Borrowed const alias to a one-element container whose host value
   * is refreshed from the device.
   */
  const CudaContainer<double> &getThermostatForceOld(void) const;

  /**
   * @brief Returns the piston predictor-corrector iteration count.
   *
   * @return A positive dimensionless count.
   */
  int getMaxPredictorCorrectorIterations(void) const;

  /**
   * @brief Returns the reference pressure tensor.
   *
   * @return Borrowed const alias to nine row-major values in atmospheres whose
   * host values are refreshed from the device.
   */
  const CudaContainer<double> &getReferencePressureTensor(void) const;

  /**
   * @brief Reports whether the constant-surface-tension branch is enabled.
   *
   * @return `true` when the lateral reference pressures follow the normal
   * one.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  bool usingConstantSurfaceTension(void) const;

  /**
   * @brief Returns the surface tension of one interface.
   *
   * @return The value in dyne per centimeter.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  double getSurfaceTension(void) const;

  /**
   * @brief Returns the number of interfaces in the cell.
   *
   * @return A positive count.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  int getNumSurfaces(void) const;

  /**
   * @brief Returns the attached context's authoritative crystal symmetry.
   *
   * @return `CRYSTAL::UNSET` before context attachment; otherwise the value
   * returned by @ref CharmmContext::getCrystalType. No independent integrator
   * crystal value is stored.
   */
  CRYSTAL getCrystalType(void) const;

  /**
   * @brief Returns the Langevin-piston mass array.
   *
   * @return Borrowed const alias with one, two, or three masses per Cartesian
   * axis, as set, in active crystal-degree-of-freedom order, or an empty
   * container before crystal configuration. Host values are refreshed from
   * the device.
   */
  const CudaContainer<double> &getPistonMass(void) const;

  /**
   * @brief Returns the Langevin-piston friction coefficient.
   *
   * @return The friction in inverse picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * piston state no longer matches the context crystal type.
   */
  double getPistonFriction(void) const;

  /**
   * @brief Returns on-step piston positions.
   *
   * @return Borrowed const alias to one, two, or three values in angstroms
   * whose host values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonPosition(void) const;

  /**
   * @brief Returns half-step piston positions.
   *
   * @return Borrowed const alias to one, two, or three values in angstroms
   * whose host values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonPositionHalfStep(void) const;

  /**
   * @brief Returns on-step piston velocities.
   *
   * @return Borrowed const alias to one, two, or three values in angstroms per
   * AKMA time whose host values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonVelocity(void) const;

  /**
   * @brief Returns current piston position increments.
   *
   * @return Borrowed const alias to angstrom-valued increments whose host
   * values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonDelta(void) const;

  /**
   * @brief Returns previous piston position increments.
   *
   * @return Borrowed const alias to angstrom-valued increments whose host
   * values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonDeltaOld(void) const;

  /**
   * @brief Returns predicted piston position increments.
   *
   * @return Borrowed const alias to angstrom-valued increments whose host
   * values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonDeltaPredicted(void) const;

  /**
   * @brief Returns piston delta-pressure values.
   *
   * @return Borrowed const alias to one, two, or three values in atmospheres
   * per angstrom whose host values are refreshed from the device.
   */
  const CudaContainer<double> &getPistonPressureDifference(void) const;

  /**
   * @brief Returns the piston RNG seed.
   *
   * @return The dimensionless 64-bit seed.
   */
  std::uint64_t getPistonRngSeed(void) const;

  /**
   * @brief Returns the recorded piston RNG sequence position.
   *
   * @return A dimensionless position advanced once per predictor-corrector
   * iteration.
   */
  unsigned long long int getRngSequencePos(void) const;

  /**
   * @brief Copies piston RNG state to an opaque string.
   *
   * @return A newly allocated string containing the position and one Philox
   * state per active crystal degree of freedom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * crystal is configured or RNG state is absent.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if stream
   * synchronization or device-to-host copying fails.
   * @throws std::bad_alloc If host state or result allocation fails.
   */
  std::string getRngStates(void) const;

  /**
   * @brief Returns the conserved energy of the extended system.
   *
   * @return The potential and corrected on-step kinetic energies of the atoms
   * plus the potential and kinetic energies of the piston and the heat bath,
   * with the high-frequency correction when the bath is off, in kcal/mol, at
   * the coordinates that the latest correction started from. The correction
   * at the start of a step computes it when the step before computed the
   * energies and, with the bath off, the step before that too; zero before
   * such a step.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getCrystalTotalEnergy(void) const;

  /**
   * @brief Returns the potential energy of the piston and the heat bath.
   *
   * @return The reference pressure times the volume, minus the target surface
   * tension times the area of the cell, plus `2 K_ref` times the bath
   * position, at the latest step, in kcal/mol.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getCrystalPotentialEnergy(void) const;

  /**
   * @brief Returns the temperature of the piston.
   *
   * @return Twice the kinetic energy of the piston's on-step velocities over
   * Boltzmann's constant times the piston degrees of freedom, at the latest
   * step, in kelvin.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getCrystalTemperature(void) const;

  /**
   * @brief Estimates a commonly used Nose-Hoover coupling mass.
   *
   * @return `0.2` times the sum of the context atom masses.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no context is attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the masses
   * cannot be copied to the host.
   */
  double estimateThermostatMass(void) const;

  /**
   * @brief Estimates a commonly used piston mass per Cartesian axis.
   *
   * @return `0.02` times the sum of the context atom masses.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no context is attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the masses
   * cannot be copied to the host.
   */
  double estimatePistonMass(void) const;

protected:
  /**
   * @brief Validates the context crystal and box and initializes
   * pressure-controlled state.
   *
   * First attachment or a changed crystal layout allocates piston storage
   * with zero masses and resets the piston history and the averages. Every
   * initialization puts the heat bath at rest and updates the friction
   * factors. The scalar Nose-Hoover mass, reference settings, friction
   * coefficient, seed, and RNG sequence position are preserved. RNG states
   * and particle displacement history are rebuilt from current state.
   * Particle velocities are retained, except that the leapfrog start-up
   * removes their net motion and, with holonomic constraints, recomputes them
   * from the constrained start-up displacements. Configure crystal-sized
   * masses after this call. Reinitializing the same layout preserves configured
   * masses, friction, the piston displacements, and the averages. A failed
   * layout rebuild invalidates the derived piston-size marker, so state access
   * remains blocked until a subsequent initialization succeeds; a failed
   * reinitialization of the current layout leaves it usable.
   */
  void initializeImpl(void) override;

  /** @brief Executes one synchronized pressure-controlled step. */
  void propagateOneStepImpl(void) override;

  /**
   * @brief Sizes the predicted displacements, the barostat's reduction
   * workspace, and the leapfrog arrays.
   *
   * @param[in] numAtoms Non-negative number of context atoms.
   */
  void resizeAtomArrays(const int numAtoms) override;

  /**
   * @brief Removes the center-of-mass motion of the displacements and puts
   * the heat bath at rest when it is enabled.
   */
  void removeCenterOfMassMotion(void) override;

  /**
   * @brief Computes the state a run starts from, with its pressure when no
   * pressure is known, and, for a new trajectory, the estimates of the
   * extended-system energies before the start.
   *
   * @param[in] energiesNeeded Whether a starting subscriber needs energies.
   * @param[in] pressureNeeded Whether a starting subscriber needs the
   * pressure.
   */
  void computeRunStartState(const bool energiesNeeded,
                            const bool pressureNeeded) override;

  /**
   * @brief Rejects state cached for a different context crystal layout.
   *
   * Before attachment this is a no-op, preserving constructor inspection and
   * scalar configuration. A stale or failed layout throws NotInitialized with
   * instructions to reinitialize. The base and leapfrog state getters, restart
   * loading, and propagation dispatch this override, including through a
   * base-class handle.
   */
  void requireCurrentState(void) const override;

  /**
   * @brief Reports that every step computes the pressure, which drives the
   * piston in the next step.
   *
   * @return `true`.
   */
  bool isPressureDueAfterStep(void) const override;

  /**
   * @brief Reports whether the step in progress needs the energies.
   *
   * Without the heat bath, the extended-system total that a report shows has
   * a high-frequency correction, which the correction at the start of the
   * reported step computes from the energies of the two steps before that
   * step, so the step two before a report also needs them.
   *
   * @return `true` when the base rule selects the step or, without the heat
   * bath, when a subscriber that needs energies reports after the step two
   * after it.
   */
  bool areEnergiesDueAfterStep(void) const override;

  /**
   * @brief Returns the integrator name recorded in apoCHARMM restart files.
   *
   * @return `LANGEVIN_PISTON`.
   */
  std::string getRestartKind(void) const override;

  /**
   * @brief Rejects piston displacements beyond the active degrees of freedom
   * and thermostat state that a disabled thermostat cannot hold.
   *
   * @param[in] snapshot Parsed restart file.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * the snapshot has displacements for inactive cell components.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * a CHARMM file carries Nose-Hoover state while the thermostat is disabled.
   */
  void
  validateRestartSnapshot(const apo::RestartSnapshot &snapshot) const override;

  /**
   * @brief Restores the piston RNG states of an apoCHARMM restart file, or
   * starts a new sequence with the configured seed for a CHARMM file.
   *
   * @param[in] snapshot Parsed restart file.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * the restored state count does not equal the piston degrees of freedom.
   */
  void restoreRestartRng(const apo::RestartSnapshot &snapshot) override;

  /**
   * @brief Installs the file's piston displacements and the position,
   * velocity, and velocity change of the Nose-Hoover extended variable.
   *
   * @param[in] snapshot Parsed restart file.
   */
  void
  restoreRestartExtendedState(const apo::RestartSnapshot &snapshot) override;

protected:
  /**
   * @brief Validates context crystal/box and derives the required piston size.
   *
   * @return One, two, or three for cubic, tetragonal, or orthorhombic symmetry.
   * @throws ApoCharmmError If the context is absent, its crystal is unset, or
   * the finite positive box dimensions do not match the declared symmetry.
   */
  int computePistonDegreesOfFreedom(void) const;

protected:
  /** @brief Selects whether predictor-corrector updates include Nose-Hoover. */
  bool m_UsingNoseHooverThermostat;

  /** @brief Holds the state and kernels of the Nose-Hoover heat bath. */
  CudaNoseHooverThermostat m_NoseHooverThermostat;

  /** @brief Stores one predicted displacement record per context atom. */
  CudaContainer<double4> m_CoordsDeltaPredicted;

  /** @brief Holds the state and kernels of the Langevin piston. */
  CudaLangevinPistonBarostat m_LangevinPistonBarostat;

  /**
   * @brief Stores the four kinetic-energy estimates of the corrector passes
   * and the final pass, in the order of
   * @ref CudaIntegrator::m_KineticEnergyEstimators.
   */
  CudaContainer<double> m_KineticEnergyEstimatorsPredicted;

  /**
   * @brief Stores the extended-system energies and their history.
   *
   * Elements 0 to 2 are the conserved total energy and the potential energy
   * in kcal/mol and the piston temperature in kelvin; elements 3 and 4 the
   * kinetic energies of the atoms and the piston at the later half steps of
   * the latest two corrections; element 5 the potential energy of the atoms
   * and the piston at the coordinates that the latest correction with
   * computed energies started from.
   */
  CudaContainer<double> m_CrystalEnergies;

  /**
   * @brief Records whether elements 3 and 4 of @ref m_CrystalEnergies hold
   * the kinetic energies of earlier steps.
   */
  bool m_HasCrystalKineticEnergyHistory;

  /**
   * @brief Records whether element 5 of @ref m_CrystalEnergies holds the
   * potential energy of the previous step.
   */
  bool m_HasCrystalPotentialEnergyOld;

  /** @brief Stores the positive predictor-corrector iteration count. */
  int m_MaxPredictorCorrectorIterations;
};
