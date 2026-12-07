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

/**
 * @brief Holds the state and kernels of a Nose-Hoover heat bath.
 *
 * The heat bath has one extended variable. Each update computes the change of
 * its velocity over one step,
 * `2 dt (K - K_ref) / Q`, and integrates the velocity with the trapezoid rule
 * from the previous step's velocity and change, where `K` is the selected
 * kinetic-energy estimator, `K_ref` the reference kinetic energy, and `Q` the
 * coupling mass. The state keeps the historical names of the change, "force"
 * and "old force". The position of the extended variable does not act on the
 * atoms; it enters the conserved energy of the extended system, as `2 K_ref`
 * times the position, and the restart files.
 *
 * The coupling mass defaults to 100 kcal/mol times AKMA time squared, the
 * value CHARMM uses for its Hoover heat bath; `estimateMass()` gives another
 * commonly used value. A zero mass acts as an infinite one: the velocity
 * change is zero, so a bath at rest stays at rest and does not couple, as
 * CHARMM's `DYNA NOSE` treats a zero `QREF`.
 *
 * Kernels and copies are ordered on the stream set by `setStream()`.
 *
 * @see cuda_integrators
 */
class CudaNoseHooverThermostat {
public:
  /**
   * @brief Constructs a heat bath with a coupling mass of 100 and zero state.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the state
   * cannot be allocated or initialized.
   */
  CudaNoseHooverThermostat(void);

public:
  /**
   * @brief Sets the stream that orders the heat bath's work.
   *
   * @param[in] stream Shared owner of the stream; the heat bath retains it.
   */
  void setStream(std::shared_ptr<cudaStream_t> stream);

  /**
   * @brief Sets the coupling mass.
   *
   * @param[in] mass Finite non-negative coupling mass `Q`; zero turns the
   * coupling off.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `mass` is non-finite or negative.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the value
   * cannot be copied to the device.
   */
  void setMass(const double mass);

  /**
   * @brief Sets the position of the extended variable.
   *
   * @param[in] position Finite dimensionless position.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `position` is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the value
   * cannot be copied to the device.
   */
  void setPosition(const double position);

  /**
   * @brief Sets the velocity of the extended variable.
   *
   * @param[in] velocity Finite velocity in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `velocity` is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the value
   * cannot be copied to the device.
   */
  void setVelocity(const double velocity);

  /**
   * @brief Sets the velocity of the previous step.
   *
   * @param[in] velocityOld Finite velocity in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `velocityOld` is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the value
   * cannot be copied to the device.
   */
  void setVelocityOld(const double velocityOld);

  /**
   * @brief Sets the velocity change of the current step.
   *
   * @param[in] force Finite change in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `force` is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the value
   * cannot be copied to the device.
   */
  void setForce(const double force);

  /**
   * @brief Sets the velocity change of the previous step.
   *
   * A zero previous change makes the next update use the current change for
   * both trapezoid points.
   *
   * @param[in] forceOld Finite change in inverse AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::InvalidArgument` if
   * `forceOld` is non-finite.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the value
   * cannot be copied to the device.
   */
  void setForceOld(const double forceOld);

  /**
   * @brief Zeroes the position, the velocities, and the velocity changes.
   *
   * The coupling mass is unchanged.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the state
   * cannot be zeroed on the device.
   */
  void reset(void);

public:
  /**
   * @brief Returns the coupling mass.
   *
   * @return One value, without a device-to-host transfer.
   */
  const CudaContainer<double> &getMass(void) const;

  /**
   * @brief Returns the position of the extended variable.
   *
   * @return One dimensionless value, without a device-to-host transfer.
   */
  const CudaContainer<double> &getPosition(void) const;

  /**
   * @brief Returns the velocity of the extended variable.
   *
   * @return One value in inverse AKMA time, without a device-to-host
   * transfer.
   */
  const CudaContainer<double> &getVelocity(void) const;

  /**
   * @brief Returns the velocity of the previous step.
   *
   * @return One value in inverse AKMA time, without a device-to-host
   * transfer.
   */
  const CudaContainer<double> &getVelocityOld(void) const;

  /**
   * @brief Returns the velocity change of the current step.
   *
   * @return One value in inverse AKMA time, without a device-to-host
   * transfer.
   */
  const CudaContainer<double> &getForce(void) const;

  /**
   * @brief Returns the velocity change of the previous step.
   *
   * @return One value in inverse AKMA time, without a device-to-host
   * transfer.
   */
  const CudaContainer<double> &getForceOld(void) const;

  /**
   * @brief Returns a commonly used coupling mass.
   *
   * @param[in] totalMass Total atomic mass in atomic mass units.
   *
   * @return `0.2 * totalMass`.
   */
  static double estimateMass(const double totalMass);

public:
  /**
   * @brief Copies the current velocity and change to the previous ones.
   *
   * A step calls this once, before its first update.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if a copy
   * cannot be enqueued.
   */
  void saveOldState(void);

  /**
   * @brief Updates the velocity and its change from a kinetic energy.
   *
   * One thread computes the change `2 dt (K - K_ref) / Q` from the selected
   * estimator, or zero for a zero mass `Q`, and the trapezoid velocity from
   * the old velocity and change. A zero old change is first replaced by the
   * new one.
   *
   * @param[in] kineticEnergyEstimators Device container whose element 0 is
   * the three-point and element 1 the on-step kinetic-energy estimator, in
   * kcal/mol.
   * @param[in] referenceKineticEnergy Kinetic energy of the reference
   * temperature in kcal/mol.
   * @param[in] usingLegacyTemperature Whether the on-step estimator drives the
   * heat bath instead of the three-point one.
   * @param[in] timeStep Positive time step in AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void updateThermostat(const CudaContainer<double> &kineticEnergyEstimators,
                        const double referenceKineticEnergy,
                        const bool usingLegacyTemperature,
                        const double timeStep);

  /**
   * @brief Advances the position of the extended variable by one step.
   *
   * The position moves by `v dt + f dt / 2`, where `v` is the velocity and
   * `f` the velocity change of the step's last update.
   *
   * @param[in] timeStep Positive time step in AKMA time.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void updatePosition(const double timeStep);

private:
  /** @brief Stores the coupling mass `Q`. */
  CudaContainer<double> m_Mass;

  /** @brief Stores the position of the extended variable. */
  CudaContainer<double> m_Position;

  /** @brief Stores the velocity of the extended variable. */
  CudaContainer<double> m_Velocity;

  /** @brief Stores the velocity of the previous step. */
  CudaContainer<double> m_VelocityOld;

  /** @brief Stores the velocity change of the current step. */
  CudaContainer<double> m_Force;

  /** @brief Stores the velocity change of the previous step. */
  CudaContainer<double> m_ForceOld;

  /** @brief Retains the stream that orders the heat bath's work. */
  std::shared_ptr<cudaStream_t> m_Stream;
};
