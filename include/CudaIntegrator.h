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

#include "CharmmContext.h"
#include "CudaContainer.h"
#include "CudaHolonomicConstraint.h"
#include "CudaPressureCalculator.h"
#include "Subscriber.h"
#include "Timer.h"

#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

/**
 * @brief Provides shared lifecycle, scheduling, and statistics for CUDA
 * integrators.
 *
 * `CudaIntegrator` owns the trajectory counters, the CUDA stream, the
 * optional holonomic-constraint helper and its reference coordinates, the
 * subscriber schedule, the neighbor-list and center-of-mass schedules, the
 * degrees of freedom, the temperature and pressure statistics, and a
 * retained @ref CharmmContext. Concrete integrators implement the protected
 * initialization, restart, and one-step hooks.
 *
 * **Temperature.** Every step computes four kinetic-energy estimates after
 * the holonomic constraints and the on-step velocities, before the Nose-Hoover
 * or piston correction of the new displacement, which the next step makes.
 * Element 0 is the three-point estimator, the mean of the kinetic energies of
 * the two half-step velocities and the on-step velocity, element 1 the on-step
 * estimator, and elements 2 and 3 the kinetic energies of the earlier and the
 * later half-step velocities, which for the leapfrog integrators are the
 * half-step displacements over the time step. The three-point estimator is the
 * default, a deliberate difference from CHARMM, which reports the on-step value
 * to keep its legacy output; `useLegacyTemperature(true)` selects the on-step
 * one. Temperatures use the integrator's degrees of freedom
 * (`getNumDegreesOfFreedom()`). The running averages cover every step since
 * the last reset, center-of-mass step, or start from changed coordinates or
 * velocities.
 *
 * **High-frequency correction.** Every step also updates the corrected
 * kinetic energy, the mean of the later half-step kinetic energies of the
 * step and of the step before it, and, when the step and the one before it
 * computed the energies, the correction and the corrected total energy.
 * They always use the on-step kinetic energy, whichever estimator the
 * temperatures report.
 *
 * **Center of mass and degrees of freedom.** The integrator removes net
 * translation along x, y, and z under P1 and along x only under P21, whose
 * screw axis leaves net motion along y and z free. It removes none while
 * atoms are fixed, while a force holds the system in place
 * (`ForceManager::anchorsSystem()`), or for Langevin dynamics. The degrees
 * of freedom are the context's count minus the removed motions. A leapfrog
 * removal subtracts the mass-weighted mean of the displacements into the
 * current coordinates before the step computes the next ones, and every
 * leapfrog start-up first subtracts the mean velocity; velocity Verlet
 * subtracts the mean velocity. The trajectory continues after a removal;
 * CHARMM instead restarts its dynamics after each removal, a deliberate
 * difference.
 *
 * **Pressure.** A step computes the pressure only when it is needed: when the
 * pressure frequency set by `setPressureFrequency()` selects the step, or when
 * a subscriber that reports after the step declares that it needs the
 * pressure (`Subscriber::needsPressure()`). `CudaLangevinPistonIntegrator`
 * computes it in every step and at every run start that has none, and a run
 * that a subscriber needing the pressure starts also computes the pressure of
 * its starting state. A step that does not compute the pressure costs nothing
 * extra. The pressure averages therefore cover only the steps that computed the
 * pressure, while CHARMM computes it in every step. The pressure getters return
 * the latest computed values and throw when no pressure has been computed since
 * the last initialization, restart load, or start from changed coordinates or
 * velocities.
 *
 * Energies are computed in the same way: for a step whose reporting
 * subscribers need them (`Subscriber::needsEnergies()`) and for the step
 * before it, whose energy the high-frequency correction of the report uses,
 * or for every step while an energy-change tolerance is set. The Langevin
 * piston without its heat bath also computes them one step earlier, for the
 * correction of its extended-system total.
 *
 * **Timing.** `propagate()` measures the wall time of each call and of
 * its subscriber callbacks with @ref Timer objects, reading the clocks
 * where the host already waits for the GPU, and adds every completed call
 * to the @ref TimerProfile under `getIntegratorName()`.
 *
 * The class is a polymorphic base but is not abstract. Direct calls to the
 * base implementation's initialization, restart, or one-step hooks throw
 * `ApoCharmmErrorCode::NotImplemented`.
 *
 * Context attachment and propagation are not thread-safe. Serialize all
 * operations involving one integrator, its context, or its subscribers.
 *
 * @warning The class does not declare copy or move operations. Treat native
 * integrator objects as non-copyable because their resource-owning members do
 * not have safe implicit-copy semantics.
 * @see cuda_integrators
 */
class CudaIntegrator : public std::enable_shared_from_this<CudaIntegrator> {
public:
  /**
   * @brief Constructs an unattached base integrator with no time step.
   *
   * The constructor creates the integrator stream. The initial public time
   * step is zero, the nonbonded list is rebuilt when the displacement
   * heuristic asks for it, molecules return to the primary cell every 50
   * steps, center-of-mass removal is off, the reference temperature is
   * 298.15 K, the three-point estimator is selected, the pressure frequency
   * is zero, and no energy-change tolerance is set. The intervals and the
   * temperature are CHARMM's defaults. CHARMM checks the energy change with
   * a tolerance of 20 kcal/mol; apoCHARMM leaves the check off so that only
   * report steps compute energies.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the CUDA
   * stream cannot be created or the statistics cannot be allocated.
   * @throws std::bad_alloc If allocation of a stream owner fails.
   *
   * @post No context or subscriber is attached.
   */
  CudaIntegrator(void);

  /**
   * @brief Constructs an unattached integrator with a time step.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `timeStep` is non-finite or not positive.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the CUDA
   * stream cannot be created.
   * @throws std::bad_alloc If allocation of a stream owner fails.
   *
   * @post The time step is stored internally in AKMA time.
   */
  CudaIntegrator(const double timeStep);

  /**
   * @brief Destroys the base integrator and its CUDA stream.
   *
   * Destruction releases retained context, constraint, and subscriber owners
   * only when the corresponding shared-pointer graph permits it. CUDA stream
   * cleanup failures are discarded.
   */
  virtual ~CudaIntegrator(void) noexcept;

public:
  /**
   * @brief Sets the public integrator time step.
   *
   * @param[in] timeStep Finite positive time step in picoseconds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `timeStep` is non-finite or not positive.
   *
   * @post The internal scalar contains `timeStep / 0.0488882129` AKMA time.
   * @warning This method does not rebuild an attached holonomic-constraint
   * helper or reinitialize concrete-integrator coefficients and displacement
   * history. Configure the time step before attaching a context.
   */
  void setTimeStep(const double timeStep);

  /**
   * @brief Attaches a context and initializes concrete integrator state.
   *
   * The method retains `context`, sizes the per-atom work arrays, snapshots the
   * context's holonomic-constraint setting, constructs and sets up the
   * constraint helper when required, zeroes the motion of fixed atoms, and
   * invokes the concrete `initializeImpl()` hook.
   *
   * @param[in] context Non-null shared context owner. The shared owner is
   * copied and retained on success.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `context` is null or a context has already been attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the context atom count is not initialized or a concrete integrator lacks
   * required state such as a piston crystal type.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * the direct base initialization hook is reached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if allocation,
   * setup, transfer, kernel launch, or synchronization fails.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` for a
   * concrete runtime initialization failure.
   * @throws std::bad_alloc If host or shared-owner allocation fails.
   *
   * @pre Configure the time step and all concrete initialization prerequisites
   * before this call. In particular, a Langevin-piston integrator requires a
   * supported crystal type.
   * @post On success, the context is retained and concrete device state is
   * initialized.
   * @post On failure, the retained context and constraint helper are cleared.
   * Per-atom arrays resized before the failure may remain resized.
   * @warning A second attachment is not supported, even when the argument is
   * the same context.
   */
  virtual void setCharmmContext(std::shared_ptr<CharmmContext> context) final;

  /**
   * @brief Sets the nonbonded neighbor-list update interval or heuristic.
   *
   * A positive `freq` rebuilds the list every `freq` steps. A negative `freq`
   * tests every `-freq` steps whether an atom has moved by more than half the
   * buffer between the cutoff and `ctofnb` since the last rebuild and
   * rebuilds the list when one has; `-1`, the default, tests every step. The
   * test needs a buffer of at least 1 angstrom. An image update (see
   * `setImageUpdateFrequency()`) always rebuilds the list. `propagate()`
   * updates the images and the list before its first step, so the schedule
   * starts with the call's second step.
   *
   * @param[in] freq Nonzero, dimensionless number of steps.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `freq` is zero.
   */
  void setNonbondedListUpdateFrequency(const int freq);

  /**
   * @brief Sets the interval of the image updates.
   *
   * An image update moves every molecule whose center has left the primary
   * cell back into it and then rebuilds the nonbonded list. A positive
   * `freq` updates the images every `freq` steps, 50 by default; a negative
   * `freq` updates them whenever the nonbonded-list heuristic asks for a
   * rebuild, which needs a negative nonbonded-list interval.
   *
   * @param[in] freq Nonzero, dimensionless number of steps.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `freq` is zero.
   */
  void setImageUpdateFrequency(const int freq);

  /**
   * @brief Sets the center-of-mass-removal interval.
   *
   * A leapfrog step whose completed-step count after it is a multiple of
   * `freq`, and a velocity Verlet step whose count before it is (the first
   * step of a trajectory included), remove the net translation that the
   * integrator's rules remove (see the class description), restart the
   * running temperature averages, and reset a Nose-Hoover heat bath, even
   * when the rules remove nothing; a leapfrog start-up also removes the net
   * translation from the velocities.
   *
   * @param[in] freq Non-negative, dimensionless number of steps; zero, the
   * default, turns removal off. Every integrator except Langevin dynamics
   * needs a positive value to propagate, because the particle-mesh Ewald
   * forces do not sum exactly to zero and let the net momentum drift.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `freq` is negative.
   */
  void setRemoveCenterOfMassFrequency(const int freq);

  /**
   * @brief Sets the interval of the steps that always compute the pressure.
   *
   * A step computes the pressure when the completed-step count after it is a
   * multiple of `freq`, in addition to the steps whose reporting subscribers
   * need it. `CudaLangevinPistonIntegrator` computes the pressure in every
   * step regardless of this value.
   *
   * @param[in] freq Non-negative, dimensionless number of steps. Zero, the
   * default, computes the pressure only for subscribers that need it.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `freq` is negative.
   */
  void setPressureFrequency(const int freq);

  /**
   * @brief Sets the largest change of the total energy allowed in one step.
   *
   * While the tolerance is positive, every step computes the energies. From
   * the third step after a reset of the temperature averages, a step throws
   * when its high-frequency-corrected total energy differs from the previous
   * step's by more than the tolerance and by more than a tenth of the
   * high-frequency-corrected kinetic energy.
   *
   * @param[in] tolerance Finite non-negative energy in kcal/mol; zero, the
   * default, turns the check off.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `tolerance` is non-finite or negative.
   */
  void setEnergyChangeTolerance(const double tolerance);

  /**
   * @brief Sets the reference temperature.
   *
   * @param[in] referenceTemperature Finite non-negative temperature in kelvin.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `referenceTemperature` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   *
   * @note Integrators that derive coefficients from the temperature, such as
   * the Langevin piston's random forces, update them.
   */
  virtual void setReferenceTemperature(const double referenceTemperature);

  /**
   * @brief Selects the estimator that the instantaneous and average
   * temperatures report.
   *
   * @param[in] usingLegacyTemperature `true` selects element 1, the legacy
   * (on-step) estimator that CHARMM reports; `false`, the default, selects
   * element 0, the three-point estimator. The Nose-Hoover heat bath also uses
   * the selected estimator.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   */
  void useLegacyTemperature(const bool usingLegacyTemperature);

  /**
   * @brief Resets the temperature and pressure running averages.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if an average
   * cannot be reset on the device.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   *
   * @post Both window sizes and every average are zero.
   */
  void resetAverages(void);

public:
  /**
   * @brief Returns the name of the integrator's class.
   *
   * The timer report names the integrator's throughput line with it.
   *
   * @return A string literal, the class name, for example
   * `"CudaLangevinPistonIntegrator"`; `"CudaIntegrator"` for the base class.
   * Every derived integrator overrides this method, and an override must
   * also return a string literal, because the C ABI hands the pointer out
   * without copying it.
   */
  virtual const char *getIntegratorName(void) const;

  /**
   * @brief Returns the public integrator time step.
   *
   * @return The configured time step in picoseconds, or zero for a
   * default-constructed base object whose time step has not been set.
   */
  double getTimeStep(void) const;

  /**
   * @brief Returns the retained context.
   *
   * @return A copied shared owner of the context, or an empty
   * `std::shared_ptr` before attachment. The returned owner can keep the
   * context alive independently of this integrator.
   */
  std::shared_ptr<CharmmContext> getCharmmContext(void) const;

  /**
   * @brief Returns the nonbonded neighbor-list update interval.
   *
   * @return A positive number of steps between rebuilds, or a negative number
   * of steps between heuristic tests.
   */
  int getNonbondedListUpdateFrequency(void) const;

  /**
   * @brief Returns the interval of the image updates.
   *
   * @return A positive number of steps, or a negative value for updates that
   * follow the nonbonded-list heuristic.
   */
  int getImageUpdateFrequency(void) const;

  /**
   * @brief Returns the center-of-mass-removal interval.
   *
   * @return A non-negative number of steps; zero when removal is off.
   */
  int getRemoveCenterOfMassFrequency(void) const;

  /**
   * @brief Returns the interval of the steps that always compute the
   * pressure.
   *
   * @return A non-negative number of steps; zero computes the pressure only
   * for subscribers that need it.
   */
  int getPressureFrequency(void) const;

  /**
   * @brief Returns the energy-change tolerance.
   *
   * @return The tolerance in kcal/mol; zero when the check is off.
   */
  double getEnergyChangeTolerance(void) const;

  /**
   * @brief Returns the reference temperature.
   *
   * @return The stored temperature in kelvin.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   */
  double getReferenceTemperature(void) const;

  /**
   * @brief Returns the kinetic-energy estimator selector.
   *
   * @return `true` when the selected temperatures use element 1, the on-step
   * estimator; `false` when they use element 0, the three-point estimator.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   */
  bool usingLegacyTemperature(void) const;

  /**
   * @brief Returns the attached subscriber array.
   *
   * @return Borrowed const alias to the integrator-owned vector. Each element
   * is a shared owner of a subscriber. The alias remains valid until vector
   * reallocation or integrator destruction.
   */
  const std::vector<std::shared_ptr<Subscriber>> &getSubscribers(void) const;

  /**
   * @brief Returns the wrapped completed-step counter.
   *
   * @return A dimensionless value in the range zero through `INT_MAX`.
   *
   * @note This compatibility view is derived from @ref getTotNumSteps modulo
   * `INT_MAX + 1`; it has no independent storage. Internal periodic operations
   * use the full cumulative count.
   */
  int getCurrentPropagatedStep(void) const;

  /**
   * @brief Returns the total number of completed base-loop steps.
   *
   * @return The restored restart step plus concrete steps that returned
   * successfully from `propagate()`. Subscribers observe the completed step
   * associated with their snapshot.
   */
  unsigned long long int getTotNumSteps(void) const;

  /**
   * @brief Returns the most recently requested propagation length.
   *
   * @return The positive dimensionless `numSteps` value from the most recent
   * accepted `propagate()` call, the saved NSTEP after restart loading, or zero
   * before either operation. This is request metadata, not a second clock.
   */
  int getNumSteps(void) const;

  /**
   * @brief Returns the wall-clock time of the last completed `propagate()`.
   *
   * @return Seconds that the last completed call took after its argument and
   * readiness checks, or zero before the first completed call.
   */
  double getPropagationWallTime(void) const;

  /**
   * @brief Returns the wall-clock time of every completed `propagate()`.
   *
   * @return The sum of `getPropagationWallTime()` over the completed calls,
   * in seconds; a call that fails adds nothing.
   */
  double getTotalPropagationWallTime(void) const;

  /**
   * @brief Returns the integrator's degrees of freedom.
   *
   * @return The context's count minus the net translations that the
   * integrator removes, at least one; zero before a context is attached. The
   * count is updated at attachment, initialization, restart loading, and the
   * start of every `propagate()` call.
   */
  int getNumDegreesOfFreedom(void) const;

  /**
   * @brief Returns the number of steps in the temperature averages.
   *
   * @return A non-negative count.
   */
  int getAverageTemperatureWindowSize(void) const;

  /**
   * @brief Returns the number of pressures in the pressure averages.
   *
   * @return A non-negative count of the steps that computed the pressure since
   * the last reset.
   */
  int getAveragePressureWindowSize(void) const;

  /**
   * @brief Returns the kinetic-energy estimates of the latest step.
   *
   * @return Borrowed const alias to a four-element container in kcal/mol
   * whose host values are refreshed from the device. Element 0 is the
   * three-point estimator, element 1 the on-step estimator, and elements 2
   * and 3 the kinetic energies of the earlier and the later half-step
   * velocities. Before the first step of a run, they describe the state the
   * run starts from.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getKineticEnergyEstimators(void) const;

  /**
   * @brief Returns both running-temperature estimators.
   *
   * @return Borrowed const alias to a two-element container in kelvin, the
   * averages of the three-point and the on-step estimators, whose host values
   * are refreshed from the device.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getAverageTemperatureEstimators(void) const;

  /**
   * @brief Returns the high-frequency-corrected kinetic energy.
   *
   * @return The mean of the kinetic energies of the later half-step
   * velocities of the latest step and of the step before it, in kcal/mol.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getHighFrequencyCorrectedKineticEnergy(void) const;

  /**
   * @brief Returns the high-frequency correction of the total energy.
   *
   * The correction is
   * `(K(n-1/2) - K(n) + U(n-1) - U(n)) / 3 + (K(n-3/2) - K(n+1/2)) / 12`,
   * where `K(n)` is the on-step kinetic energy, the other `K` the kinetic
   * energies of the half-step velocities, and `U` the potential energies
   * of the step and of the step before it.
   *
   * @return The value of the latest step that computed the energies after a
   * step that also computed them, in kcal/mol; zero before such a step.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getHighFrequencyCorrection(void) const;

  /**
   * @brief Returns the high-frequency-corrected total energy.
   *
   * @return The potential energy plus the on-step kinetic energy plus the
   * high-frequency correction of the same step, in kcal/mol; zero before a
   * step computed the correction.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getHighFrequencyCorrectedTotalEnergy(void) const;

  /**
   * @brief Returns the internal virial of the latest pressure.
   *
   * @return Borrowed const alias to nine row-major values in kcal/mol, the
   * force virial plus the holonomic-constraint virial, whose host values are
   * refreshed from the device.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been computed since the last initialization, restart
   * load, or start from changed coordinates or velocities, or if concrete
   * state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getInternalVirial(void) const;

  /**
   * @brief Returns the latest pressure tensor.
   *
   * @return Borrowed const alias to nine row-major values in atmospheres whose
   * host values are refreshed from the device.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been computed since the last initialization, restart
   * load, or start from changed coordinates or velocities, or if concrete
   * state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getInstantaneousPressureTensor(void) const;

  /**
   * @brief Returns the latest scalar pressure.
   *
   * @return Borrowed const alias to one value in atmospheres, a third of the
   * tensor's trace, whose host value is refreshed from the device.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been computed since the last initialization, restart
   * load, or start from changed coordinates or velocities, or if concrete
   * state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getInstantaneousPressureScalar(void) const;

  /**
   * @brief Returns the running-average pressure tensor.
   *
   * @return Borrowed const alias to nine row-major values in atmospheres whose
   * host values are refreshed from the device.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been averaged since the last reset, or if concrete state
   * no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getAveragePressureTensor(void) const;

  /**
   * @brief Returns the running-average scalar pressure.
   *
   * @return Borrowed const alias to one value in atmospheres whose host value
   * is refreshed from the device.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been averaged since the last reset, or if concrete state
   * no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  const CudaContainer<double> &getAveragePressureScalar(void) const;

  /**
   * @brief Returns the selected running-average temperature.
   *
   * @return The average of the estimator that `usingLegacyTemperature()`
   * selects, in kelvin; zero for an empty window.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * concrete state no longer matches the context configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the copy
   * fails.
   */
  double getAverageTemperature(void) const;

  /**
   * @brief Computes the selected instantaneous temperature.
   *
   * @return The kinetic-energy estimator that `usingLegacyTemperature()`
   * selects, converted to kelvin with the integrator's degrees of freedom.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context is attached or concrete state no longer matches the context
   * configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the kinetic
   * energy cannot be transferred to the host.
   */
  double getInstantaneousTemperature(void) const;

  /**
   * @brief Computes the planar surface tension of the latest pressure.
   *
   * @return `0.5 * Lz * (Pzz - 0.5 * (Pxx + Pyy))` converted to dyne per
   * centimeter, where `Lz` is the current box length along z.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no context is attached, no pressure has been computed since the last
   * initialization, restart load, or start from changed coordinates or
   * velocities, or concrete state no longer matches the context
   * configuration.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * pressure tensor cannot be transferred to the host.
   */
  double getInstantaneousSurfaceTension(void) const;

public:
  /**
   * @brief Reinitializes concrete integrator state from the attached context.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context is attached or a concrete initialization prerequisite is absent.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * the direct base hook is reached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument`,
   * `ApoCharmmErrorCode::Runtime`, or `ApoCharmmErrorCode::Cuda` when reported
   * by the concrete initialization hook.
   * @throws std::bad_alloc If host work storage cannot be allocated.
   *
   * @post On success, concrete displacement, kinetic, constraint, and RNG state
   * has been regenerated from the current context and configuration, and no
   * pressure is held.
   * @warning Reinitialization can overwrite state restored from a restart file
   * or accumulated during earlier propagation.
   */
  virtual void initialize(void) final;

  /**
   * @brief Initializes concrete integrator state from a restart file.
   *
   * @param[in] rstFilePath Borrowed file-system path used only for this call.
   * The path is not canonicalized or retained.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if no
   * context is attached or required concrete state is missing.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * restart state is incompatible with the configured context or piston layout.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * the direct base hook is reached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the file
   * cannot be opened, parsed, or interpreted.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if restored
   * state cannot be transferred or synchronized.
   * @throws std::bad_alloc If parsing or state allocation fails.
   *
   * @warning Restart loading is not transactional. State parsed or transferred
   * before a later failure can remain observable.
   * @post On success, no pressure is held.
   * @note A successful load begins a new run: every attached subscriber's run
   * origin is cleared and the next `propagate()` fixes it at the imported step
   * count, so subscriber schedules count from the restart point. A
   * `DcdSubscriber` that already wrote frames rejects the next request; give
   * it a new path and call `openFile()` first.
   */
  virtual void
  initializeFromRestartFile(const std::filesystem::path &rstFilePath) final;

  /**
   * @brief Propagates dynamics and invokes scheduled subscriber updates.
   *
   * The method validates readiness and the center-of-mass interval, updates
   * the degrees of freedom, updates the images and the neighbor list, resets
   * the per-call step counter, and stores `numSteps`. When a subscriber that
   * needs energies or the pressure starts a run, the integrator computes the
   * state the run starts from; after an initialization, a restart load, or a
   * start from changed coordinates or velocities it computes at least the
   * starting kinetic energies. It then invokes each subscriber's
   * `onPropagationStart()` hook with the completed starting step and requested
   * length, and assigns that starting step as the run origin of every
   * subscriber that does not have one.
   *
   * When coordinates or velocities changed on the context since this
   * integrator last saw them (see
   * `CharmmContext::getCoordinatesVelocitiesRevision()`), for example by a
   * setter, `assignVelocitiesAtTemperature()`, or a minimization, the
   * trajectory starts again before the run's starting state is computed: the
   * net motion that the integrator removes leaves the velocities,
   * @ref computeStartUpState rebuilds the start-up state, the high-frequency
   * terms and the temperature averages start again, and the latest pressure is
   * forgotten. Thermostat, barostat, and random-number state continue.
   *
   * After each successful concrete step, the method increments the completed
   * and per-call counters and synchronously invokes subscribers whose report
   * frequency, read at that point, divides the number of steps completed
   * since their run origin. Successive calls therefore continue one run: a
   * subscriber with frequency 10 reports at steps 10, 20, 30, ... regardless
   * of how the steps are split across calls, and a frequency changed between
   * calls takes effect at the next step. After the last step, every
   * subscriber's `onPropagationEnd()` hook runs.
   *
   * @param[in] numSteps Positive number of dynamics steps to request.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `numSteps` is not positive, the requested final step would overflow the
   * completed-step counter, or a native participant rejects an argument.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the context, force manager, concrete integrator, or scheduled subscriber
   * lacks required state, if the center-of-mass interval is zero for an
   * integrator other than Langevin dynamics, or if the nonbonded-list
   * heuristic has a buffer below 1 angstrom.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if a
   * concrete operation or subscriber reports an unsupported operation.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if force
   * evaluation, a kernel, a transfer, or CUDA synchronization fails.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if a runtime
   * readiness check, the energy-change check, a subscriber file operation, or
   * another native runtime operation fails.
   * @throws std::runtime_error If a scheduled legacy `XYZSubscriber` has no
   * attached context.
   *
   * @pre An attached context must expose a non-null initialized force manager.
   * @post On success, exactly `numSteps` concrete steps and all matching
   * callbacks have completed, `getPropagationWallTime()` reports the call's
   * duration, and the timer profile counts the call.
   * @post The total-step counter has increased by `numSteps`, and the
   * most-recent-request counter equals `numSteps`.
   * @warning The operation is not transactional. The total-step counter records
   * only concrete steps that returned successfully. A failing concrete step may
   * have partly changed state. Earlier steps, subscriber announcements, and
   * output remain observable after a later failure.
   */
  void propagate(const int numSteps);

  /**
   * @brief Attaches one subscriber.
   *
   * The method rejects null and duplicate subscribers, obtains a shared owner
   * of this integrator, calls `subscriber->setCharmmContext(m_Context)`, calls
   * `subscriber->setIntegrator(...)`, clears the subscriber's run origin so the
   * next `propagate()` starts a new run, and appends the subscriber. The
   * schedule reads the subscriber's report frequency whenever it checks, so a
   * later change of the frequency takes effect.
   *
   * @param[in] subscriber Non-null shared subscriber owner retained on success.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `subscriber` is null, is already present, or rejects a second context or
   * integrator attachment.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * this integrator is not owned by a `std::shared_ptr` and therefore cannot
   * obtain a shared self-reference.
   * @throws std::bad_alloc If appending the subscriber cannot allocate.
   *
   * @pre Call @ref setCharmmContext with a non-null context before attaching a
   * subscriber that requires context state.
   * @post On success, the integrator and subscriber retain each other, and the
   * subscriber retains the current context.
   * @warning Attachment is not transactional. Failure after a backlink can
   * leave partial state.
   */
  void subscribe(std::shared_ptr<Subscriber> subscriber);

  /**
   * @brief Attaches subscribers sequentially in vector order.
   *
   * @param[in] subscribers Borrowed vector of shared subscriber owners. Each
   * element is passed to the single-subscriber overload and retained on
   * success.
   *
   * @note Exceptions from the single-subscriber overload propagate unchanged,
   * including `ApoCharmmError` and `std::bad_alloc`.
   *
   * @post On success, every element has been attached in input order.
   * @warning The operation is not transactional. Subscribers attached before a
   * failing element remain attached.
   */
  void subscribe(const std::vector<std::shared_ptr<Subscriber>> &subscribers);

  /**
   * @brief Removes one subscriber.
   *
   * @param[in] subscriber Non-null shared subscriber identity to remove. The
   * argument is borrowed for lookup; removing it releases only the integrator's
   * owner.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `subscriber` is null or is not present.
   *
   * @post On success, the subscriber is erased from the subscriber array.
   * @warning The removed subscriber still retains its context and integrator.
   * Those backlinks are not cleared, and normal resubscription of the same
   * object therefore fails.
   */
  void unsubscribe(std::shared_ptr<Subscriber> subscriber);

  /**
   * @brief Removes subscribers sequentially in vector order.
   *
   * @param[in] subscribers Borrowed vector of subscriber identities. Each
   * element is passed to the single-subscriber overload. The vector may be
   * the one `getSubscribers()` returns: the method works on a copy, so the
   * removals do not invalidate its iteration.
   *
   * @note Exceptions from the single-subscriber overload propagate unchanged.
   *
   * @post On success, every listed subscriber has been removed.
   * @warning The operation is not transactional. Subscribers removed before a
   * failing element remain removed.
   */
  void unsubscribe(const std::vector<std::shared_ptr<Subscriber>> &subscribers);

protected:
  /**
   * @brief Initializes concrete state from the attached context.
   *
   * Derived implementations may allocate work arrays, initialize RNG state,
   * calculate forces, and synchronize the primary integrator stream.
   *
   * @pre `m_Context` is non-null and the per-atom arrays are sized.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` in
   * the base implementation.
   */
  virtual void initializeImpl(void);

  /**
   * @brief Initializes concrete state from a restart file.
   *
   * @param[in] rstFilePath Borrowed restart-file path.
   *
   * @pre `m_Context` is non-null.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` in
   * the base implementation.
   */
  virtual void
  initializeFromRestartFileImpl(const std::filesystem::path &rstFilePath);

  /**
   * @brief Advances one concrete dynamics step.
   *
   * Derived implementations update context coordinates, velocities, forces,
   * and their own state. They do not update the base public step counters or
   * subscriber schedule.
   *
   * @pre `requirePropagationReady()` has succeeded.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` in
   * the base implementation.
   */
  virtual void propagateOneStepImpl(void);

  /**
   * @brief Checks whether cached concrete state matches the current context.
   *
   * The base implementation does nothing. Concrete integrators may reject stale
   * configuration before propagation, restart loading, or state access.
   * `initialize()` deliberately bypasses this check so it can rebuild state.
   */
  virtual void requireCurrentState(void) const;

  /**
   * @brief Sizes the arrays that hold one record per atom.
   *
   * The base implementation sizes the holonomic-constraint reference
   * coordinates, the neighbor-list reference coordinates, the kinetic-energy
   * and center-of-mass partial sums, and the pressure workspace.
   * Overrides size their own arrays and call the base implementation.
   *
   * @param[in] numAtoms Non-negative number of context atoms.
   */
  virtual void resizeAtomArrays(const int numAtoms);

  /**
   * @brief Zeroes the motion of the context's fixed atoms.
   *
   * The base implementation zeroes their velocities. Overrides also zero the
   * integrator's own motion state, such as displacements.
   *
   * @pre The context has fixed atoms.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * or synchronization fails.
   */
  virtual void zeroFixedAtomMotion(void);

  /**
   * @brief Applies a center-of-mass step to the integrator's state.
   *
   * `removeCenterOfMassMotionIfDue()` calls it on every center-of-mass step,
   * also when the rules remove no motion; an implementation removes the
   * motions in @ref m_RemovedMotions and resets its heat bath.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` in
   * the base implementation.
   */
  virtual void removeCenterOfMassMotion(void);

  /**
   * @brief Updates the images and rebuilds the context neighbor list.
   *
   * The base implementation calls `CharmmContext::resetNeighborList()`, which
   * moves molecules back into the primary cell, and saves the coordinates
   * that the nonbonded-list heuristic measures displacements from. Overrides
   * adjust their own state for those moves first.
   */
  virtual void resetNeighborList(void);

  /**
   * @brief Builds the start-up state from the context's coordinates and
   * velocities.
   *
   * `propagate()` calls it when coordinates or velocities changed on the
   * context since the integrator last saw them. The base implementation runs
   * `initializeImpl()`. The leapfrog integrators rebuild only their start-up
   * displacements, so that the thermostat, barostat, and random-number state
   * continue.
   *
   * @pre The context's neighbor list is current.
   */
  virtual void computeStartUpState(void);

  /**
   * @brief Computes the state that a run starts from.
   *
   * `propagate()` calls this before the first step: with `true` arguments
   * when a subscriber that needs energies or the pressure starts a run, and
   * with `false` ones otherwise. The base implementation computes nothing.
   * Unless the run continues earlier steps and nothing is asked, the
   * leapfrog and velocity Verlet integrators compute the starting kinetic
   * energies and high-frequency terms, and the energies and the pressure
   * when asked; velocity Verlet always removes the velocity components along
   * the holonomic constraints and evaluates the forces.
   *
   * @param[in] energiesNeeded Whether a starting subscriber needs energies.
   * @param[in] pressureNeeded Whether a starting subscriber needs the
   * pressure.
   */
  virtual void computeRunStartState(const bool energiesNeeded,
                                    const bool pressureNeeded);

  /**
   * @brief Reports whether the step in progress computes the pressure.
   *
   * Integrators that need the pressure in every step, such as the Langevin
   * piston, override this method.
   *
   * @return `true` when the pressure frequency selects the step or a
   * subscriber that needs the pressure reports after it.
   */
  virtual bool isPressureDueAfterStep(void) const;

  /**
   * @brief Reports whether the step in progress needs the energies.
   *
   * A concrete step asks before it computes forces, so a subscriber reports
   * the energies of the step it follows.
   *
   * Integrators whose reports need the energies of an earlier step, such as
   * the Langevin piston without its heat bath, override this method.
   *
   * @return `true` when a subscriber that needs energies reports after this
   * step or after the next one, or while an energy-change tolerance is set.
   */
  virtual bool areEnergiesDueAfterStep(void) const;

  /**
   * @brief Reports whether the integrator runs Langevin dynamics.
   *
   * The random and friction forces of Langevin dynamics act on every atom
   * independently, so such an integrator removes no global motion and needs
   * no center-of-mass interval.
   *
   * @return `false` in the base implementation.
   */
  virtual bool usesLangevinDynamics(void) const;

protected:
  /**
   * @brief Validates shared state required for propagation.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the context is absent, its force manager is absent, the force manager is
   * not initialized, or concrete state no longer matches the context.
   */
  void requirePropagationReady(void) const;

  /**
   * @brief Applies the context's fixed atoms to this integrator's state.
   *
   * When the context's fixed atoms changed since this integrator last saw
   * them, the holonomic-constraint lists are rebuilt. The motion of fixed
   * atoms is then zeroed: a fixed atom starts dynamics at rest.
   *
   * @throws ApoCharmmError Propagates holonomic-constraint setup errors, for
   * example for a partly fixed water.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * or synchronization fails.
   */
  void synchronizeFixedAtoms(void);

  /**
   * @brief Updates the removed motions and the degrees of freedom.
   *
   * No motion is removed for Langevin dynamics, while atoms are fixed, or
   * while a force holds the system in place. Otherwise P21 removes net
   * translation along x and P1 along x, y, and z. The degrees of freedom are
   * the context's count minus the removed motions, at least one.
   */
  void updateDegreesOfFreedom(void);

  /**
   * @brief Updates the images and the neighbor list when the schedule asks.
   *
   * The first step of a `propagate()` call updates nothing, because the call
   * updated both before it. Later steps update the images by the image
   * interval and rebuild the list by the nonbonded-list interval or
   * heuristic; an image update always rebuilds the list.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch,
   * transfer, or rebuild fails.
   */
  void updateNeighborListIfDue(void);

  /**
   * @brief Applies a center-of-mass step when the interval selects it.
   *
   * The step in progress is selected when the center-of-mass interval is
   * positive and `completedSteps` is a multiple of it. The method calls
   * `removeCenterOfMassMotion()` and restarts the running temperature
   * averages.
   *
   * @param[in] completedSteps Completed-step count that the interval tests:
   * the count after the step for the leapfrog integrators and the count before
   * it for velocity Verlet.
   */
  void
  removeCenterOfMassMotionIfDue(const unsigned long long int completedSteps);

  /**
   * @brief Subtracts the mass-weighted mean of a per-atom quantity along the
   * removed motions.
   *
   * The kernels run on the integrator stream: per-block partial sums of the
   * mass-weighted components and the masses, one block that adds them, and
   * the subtraction. Nothing runs when no motion is removed.
   *
   * @param[in,out] values One `double4` record per context atom whose `x`,
   * `y`, and `z` components are corrected.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a launch
   * fails.
   */
  void subtractCenterOfMassMotion(CudaContainer<double4> &values);

  /**
   * @brief Reports whether subscriber `i` reports after a coming step.
   *
   * @param[in] i Index into @ref m_Subscribers.
   * @param[in] stepsAhead One for the step in progress, two for the step
   * after it, and so on.
   * @return `true` when the subscriber has a run origin and a positive
   * interval, and that step completes a multiple of the interval since the
   * origin.
   */
  bool isSubscriberDueAfterStep(const std::size_t i,
                                const unsigned long long int stepsAhead) const;

  /**
   * @brief Adds the latest kinetic-energy estimators to the temperature
   * averages.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void updateAverageTemperature(void);

  /**
   * @brief Updates the high-frequency terms of the step and checks the
   * energy change.
   *
   * The kernel reads the on-step and the later half-step kinetic energies of
   * @ref m_KineticEnergyEstimators and, when the step computed the energies,
   * the potential energy. With a positive energy-change tolerance, the method
   * copies the terms to the host and compares the corrected total energy with
   * the previous step's. A step calls it before `updateAverageTemperature()`,
   * so the window size still counts the steps before this one.
   *
   * @param[in] energiesComputed Whether the step computed the energies.
   *
   * @pre A run start has filled the kinetic-energy history (see
   * `computeRunStartHighFrequencyTerms()`).
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the
   * energy change exceeds the tolerance.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * or the copy fails.
   */
  void updateHighFrequencyTerms(const bool energiesComputed);

  /**
   * @brief Computes the high-frequency terms of the state a run starts from.
   *
   * The kernel reads the starting kinetic energies in
   * @ref m_KineticEnergyEstimators, the potential energy when it was computed,
   * and the work of the forces over one step in element 6 of
   * @ref m_HighFrequencyTerms. The kinetic and potential energies of the steps
   * before the start are estimated from that work: the latest step, if any,
   * ends at the starting state, so the history holds none of them. When no
   * history is known, the method then fills the kinetic energies that the
   * run's first step needs. A computed potential energy of the starting state
   * is kept as the one of the step before the first step.
   *
   * @param[in] energiesComputed Whether the potential energy of the starting
   * state was computed.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void computeRunStartHighFrequencyTerms(const bool energiesComputed);

  /**
   * @brief Copies the double-precision coordinates to the single-precision
   * coordinates that the force kernels read.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void updateSinglePrecisionCoordinates(void);

  /**
   * @brief Sums the masses of the context atoms.
   *
   * @return The total mass in atomic mass units.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no context is attached.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the masses
   * cannot be copied to the host.
   */
  double computeTotalMass(void) const;

  /**
   * @brief Invokes subscribers scheduled for the just-completed step.
   *
   * The method calls `update()` of each subscriber whose report frequency,
   * read at this point, divides the number of steps completed since that
   * subscriber's run origin, so the schedule counts the steps of the run
   * rather than those of each `propagate()` call. Calls are synchronous and
   * occur in subscriber-vector order.
   *
   * @param[in,out] outputTimer Timer that runs during each `update()` call;
   * `propagate()` adds its time to the Output row of the timer profile.
   *
   * @pre Every subscriber's run origin has been assigned by `propagate()`. A
   * subscriber with frequency zero is skipped.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if a
   * subscriber has no run origin.
   * @note Any exception raised by a subscriber propagates immediately. Later
   * subscribers scheduled for the same step are not called.
   */
  void reportIfNeeded(Timer &outputTimer);

  /**
   * @brief Wraps a completed-step count into the range of `int`.
   *
   * @param[in] propagatedStep Completed-step count.
   * @return The count modulo `INT_MAX + 1`.
   */
  static int
  wrapCurrentPropagatedStep(const unsigned long long int propagatedStep);

private:
  /**
   * @brief Rejects access to a pressure that has not been computed.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been computed since the last initialization, restart
   * load, or start from changed coordinates or velocities.
   */
  void requirePressure(void) const;

  /**
   * @brief Rejects access to empty pressure averages.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * no pressure has been averaged since the last reset.
   */
  void requireAveragePressure(void) const;

  /**
   * @brief Tests whether an atom left the nonbonded-list buffer.
   *
   * @return `true` when an atom moved by more than half the difference
   * between the cutoff and `ctofnb` since the last list rebuild.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * or the copy fails.
   */
  bool hasAtomLeftNeighborListBuffer(void);

  /**
   * @brief Starts the high-frequency terms of a new trajectory.
   *
   * The corrected energies become zero and the kinetic and potential
   * energies of earlier steps become unknown, so the next run start fills
   * them.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the values
   * cannot be copied to the device.
   */
  void resetHighFrequencyTerms(void);

protected:
  /**
   * @brief Stores the internal time step in AKMA time.
   *
   * Public setters divide picoseconds by TIMFAC before storing this value.
   */
  double m_TimeStep;

  /**
   * @brief Retains the context attached to this integrator.
   *
   * The owner is empty before attachment and is cleared when attachment
   * initialization fails.
   */
  std::shared_ptr<CharmmContext> m_Context;

  /**
   * @brief Retains the optional holonomic-constraint helper.
   *
   * The helper is created during context attachment when the context reports
   * that holonomic constraints are enabled.
   */
  std::shared_ptr<CudaHolonomicConstraint> m_HolonomicConstraint;

  /**
   * @brief Stores the constraint setting captured during context attachment.
   */
  bool m_UsingHolonomicConstraints;

  /**
   * @brief Stores the context's fixed-atom revision that the holonomic
   * constraint lists were built for.
   */
  std::uint64_t m_FixedAtomsRevision;

  /**
   * @brief Stores the context's coordinate and velocity revision that the
   * start-up state was built from.
   */
  std::uint64_t m_CoordinatesVelocitiesRevision;

  /**
   * @brief Stores the reference coordinates of the holonomic constraints.
   *
   * The container has one `double4` record per context atom. A step copies
   * here the coordinates its constraints start from, which for the leapfrog
   * integrators are the ones it evaluates the forces at; the constraint
   * corrections act along the bond vectors of these coordinates. Kernels use
   * the `x`, `y`, and `z` components in angstroms.
   */
  CudaContainer<double4> m_CoordsRef;

  /**
   * @brief Owns the CUDA stream used by concrete integrator work.
   *
   * Concrete initialization and complete-step paths synchronize this stream at
   * their explicit completion boundaries.
   */
  std::shared_ptr<cudaStream_t> m_Stream;

  /**
   * @brief Stores the number of steps that the current `propagate()` call has
   * completed.
   *
   * The image and nonbonded-list intervals count these steps. `propagate()`
   * resets the value to zero before the loop and increments it after each
   * successful concrete step.
   */
  int m_StepsSinceNeighborListUpdate;

  /**
   * @brief Stores the restored step plus successfully completed base-loop
   * steps.
   */
  unsigned long long int m_TotNumSteps;

  /** @brief Stores the most recently accepted request length or saved NSTEP. */
  int m_NumSteps;

  /**
   * @brief Stores the wall-clock seconds of the last completed `propagate()`.
   */
  double m_PropagationWallTime;

  /** @brief Stores the wall-clock seconds of every completed `propagate()`. */
  double m_TotalPropagationWallTime;

  /**
   * @brief Stores the integrator's record in the timer profile; negative
   * before its first completed `propagate()`.
   */
  int m_TimerProfileIndex;

  /**
   * @brief Retains subscribers in callback order.
   *
   * Each shared pointer owns the subscriber until successful unsubscription
   * or integrator destruction.
   */
  std::vector<std::shared_ptr<Subscriber>> m_Subscribers;

  /**
   * @brief Stores the nonbonded-list interval in steps, negative for the
   * heuristic.
   */
  int m_NonbondedListUpdateFrequency;

  /**
   * @brief Stores the image interval in steps, negative for updates that
   * follow the heuristic.
   */
  int m_ImageUpdateFrequency;

  /**
   * @brief Stores the non-negative center-of-mass-removal interval in steps.
   */
  int m_RemoveCenterOfMassFrequency;

  /** @brief Stores the non-negative pressure interval in steps. */
  int m_PressureFrequency;

  /** @brief Stores the energy-change tolerance in kcal/mol; zero is off. */
  double m_EnergyChangeTolerance;

  /** @brief Stores the reference temperature in kelvin. */
  double m_ReferenceTemperature;

  /** @brief Selects kinetic-energy estimator 1 instead of estimator 0. */
  bool m_UsingLegacyTemperature;

  /** @brief Stores the integrator's degrees of freedom. */
  int m_NumDegreesOfFreedom;

  /**
   * @brief Records, for x, y, and z, whether the integrator removes net
   * translation along the axis.
   */
  std::array<bool, 3> m_RemovedMotions;

  /** @brief Stores the number of steps in the temperature averages. */
  int m_AverageTemperatureWindowSize;

  /**
   * @brief Stores the four kinetic-energy estimates of the latest step in
   * kcal/mol.
   *
   * Element 0 is the three-point estimator, element 1 the on-step estimator,
   * and elements 2 and 3 the kinetic energies of the earlier and the later
   * half-step velocities.
   */
  CudaContainer<double> m_KineticEnergyEstimators;

  /**
   * @brief Stores component-major per-block sums of the kinetic energies.
   *
   * Component `c` of block `b` is at `c * numBlocks + b`; a run start adds a
   * fifth component, the work of the forces over one step.
   */
  CudaContainer<double> m_KineticEnergyPartialSums;

  /** @brief Stores the two running-temperature estimators in kelvin. */
  CudaContainer<double> m_AverageTemperatureEstimators;

  /**
   * @brief Stores the high-frequency terms and their history in kcal/mol.
   *
   * Elements 0 to 2 are the corrected kinetic energy, the correction, and
   * the corrected total energy; elements 3 and 4 the kinetic energies of the
   * latest and the previous later half-step velocities; element 5 the
   * potential energy of the latest step that computed the energies;
   * element 6 the work of the forces over one step at the latest run start.
   */
  CudaContainer<double> m_HighFrequencyTerms;

  /**
   * @brief Records whether elements 3 and 4 of @ref m_HighFrequencyTerms hold
   * the kinetic energies of earlier steps.
   */
  bool m_HasKineticEnergyHistory;

  /**
   * @brief Records whether element 5 of @ref m_HighFrequencyTerms holds the
   * potential energy of the previous step.
   */
  bool m_HasPotentialEnergyOld;

  /** @brief Stores the previous corrected total energy for the check. */
  double m_TotalEnergyOld;

  /** @brief Records whether @ref m_TotalEnergyOld holds a value. */
  bool m_HasTotalEnergyOld;

  /**
   * @brief Stores component-major per-block sums of the mass-weighted
   * components and the masses.
   */
  CudaContainer<double> m_CenterOfMassPartialSums;

  /**
   * @brief Stores the mass-weighted sums of `x`, `y`, and `z` and the total
   * mass of the latest removal.
   */
  CudaContainer<double> m_CenterOfMass;

  /**
   * @brief Stores the coordinates of the latest neighbor-list rebuild, one
   * `double4` record per atom.
   */
  CudaContainer<double4> m_NeighborListCoords;

  /** @brief Receives the result of the nonbonded-list heuristic test. */
  CudaContainer<int> m_NeighborListUpdateFlag;

  /** @brief Computes the pressure and keeps its latest value and averages. */
  CudaPressureCalculator m_PressureCalculator;
};
