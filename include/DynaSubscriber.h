// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author:  James E. Gonzales II
//
// ENDLICENSE

#pragma once

#include "Subscriber.h"

#include <filesystem>

/**
 * @brief Writes CHARMM's `DYNA` energy blocks during dynamics.
 *
 * Each block has the layout of CHARMM's `PRINTE` (see `apo::WriteEnergyTable`).
 * A run starts with the first `CudaIntegrator::propagate()` call after
 * subscription, after a restart load, or after the run origin was cleared. The
 * subscriber then writes the header and a step-0 block with the state that
 * the integrator computes for the start of the run: the energies at the
 * starting coordinates, the kinetic energies of the starting velocities and
 * half-step velocities, the high-frequency terms, and the pressure. The
 * subscriber writes another block every `getReportFrequency()` steps of the
 * run. The step column counts the steps of the run, and the time column is the
 * completed-step count times the time step, in picoseconds.
 *
 * A block holds the values that the integrator computed in the step just
 * completed, at the coordinates that step ends with: the leapfrog
 * integrators, `CudaLeapFrogIntegrator` and the integrators derived from it,
 * move the atoms first and then evaluate the forces, and
 * `CudaVelocityVerletIntegrator` evaluates them after it moves the atoms, so
 * block `N` shows step `N`. The extended-system energies and the piston
 * temperature of the `XTLE>` line are the exception: for the Nose-Hoover and
 * Langevin piston integrators, the correction at the start of the step
 * computes them for the coordinates the step started from. The kinetic
 * energy and the temperature are those of the estimator the integrator
 * reports (`CudaIntegrator::usingLegacyTemperature()`), and the total energy is
 * their sum with the potential energy. `GRMS` is the root mean square of the
 * force components over the integrator's degrees of freedom, and for velocity
 * Verlet over three times the number of free atoms, as CHARMM computes it.
 *
 * Restraints appear in CHARMM's lines: CONS HARM and RESD under `CONSTR>`,
 * HMCM under `RESTR>`, and MMFP GEO under `MMFP>`. Other subscribed forces are
 * `USER` energy. The subscriber prints zero for the external virial and
 * pressure, which apoCHARMM does not compute. `VIRI` is the internal virial
 * of the step's pressure, the force virial plus the virial of the holonomic
 * constraints, and `VIRKe` is `-1.5 * VIRI`. `PRESSI` is the step's internal
 * pressure. With `CudaNoseHooverIntegrator` and
 * `CudaLangevinPistonIntegrator`, the subscriber fills the energies of the
 * extended system; with the piston, it also fills the surface tension and
 * the piston temperature and writes CHARMM's crystal-parameter lines.
 *
 * A subscriber constructed without a path writes its blocks to `std::cout`.
 *
 * @see subscriber
 */
class DynaSubscriber : public Subscriber {
public:
  /**
   * @brief Constructs a subscriber that writes a block every 10 steps to
   * `std::cout`.
   *
   * Ten steps is CHARMM's default `NPRINT`.
   */
  DynaSubscriber(void);

  /**
   * @brief Constructs a subscriber that writes to `std::cout` with an explicit
   * reporting interval.
   *
   * @param[in] reportFrequency Positive number of steps between blocks.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `reportFrequency` is not positive.
   */
  explicit DynaSubscriber(const int reportFrequency);

  /**
   * @brief Constructs a subscriber that writes a block every 10 steps.
   *
   * Ten steps is CHARMM's default `NPRINT`.
   *
   * @param[in] filePath Text output path. See the corresponding @ref Subscriber
   * constructor for validation and file-opening behavior.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `filePath` is empty or its parent path does not exist.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the file
   * cannot be opened for writing.
   */
  DynaSubscriber(const std::filesystem::path &filePath);

  /**
   * @brief Constructs a subscriber with an explicit reporting interval.
   *
   * @param[in] filePath Text output path.
   * @param[in] reportFrequency Positive number of steps between blocks.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `reportFrequency` is not positive, `filePath` is empty, or its parent path
   * does not exist.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the file
   * cannot be opened for writing.
   */
  DynaSubscriber(const std::filesystem::path &filePath,
                 const int reportFrequency);

  /**
   * @brief Destroys the subscriber and closes its stream.
   */
  ~DynaSubscriber(void) noexcept override = default;

public:
  /**
   * @brief Reports that a block prints the energies of the step it follows.
   *
   * @return `true`.
   */
  bool needsEnergies(void) const override;

  /**
   * @brief Reports that a block prints the pressure of the step it follows.
   *
   * @return `true`.
   */
  bool needsPressure(void) const override;

public:
  /**
   * @brief Writes the block of the step just completed.
   *
   * Without a run origin, the call starts a run at the current step, as
   * `DcdSubscriber` does, and writes the header first. A call outside
   * `CudaIntegrator::propagate()` reports the latest values the integrator
   * holds.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotInitialized` if
   * the context, integrator, or initialized force manager is missing, a file
   * path is set but its stream is closed, or the integrator holds no pressure,
   * as when `update()` is called outside `CudaIntegrator::propagate()` before
   * any step has computed one.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * the integrator is neither a `CudaLeapFrogIntegrator` nor a
   * `CudaVelocityVerletIntegrator`, or the force manager is composite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if the write
   * fails.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the
   * reduction of the forces or a device-to-host copy fails.
   */
  void update(void) override;

  /**
   * @brief Writes the header and the step-0 block when a run starts.
   *
   * The call does nothing while a run is in progress.
   *
   * @param[in] startStep Completed steps before the propagation.
   * @param[in] numSteps Steps requested by the propagation.
   *
   * @throws ApoCharmmError As @ref update.
   */
  void onPropagationStart(const unsigned long long int startStep,
                          const int numSteps) override;

private:
  /**
   * @brief Writes one block, starting a run when the origin is empty.
   */
  void writeBlock(void);
};
