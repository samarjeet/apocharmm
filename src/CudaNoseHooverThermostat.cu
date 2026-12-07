// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CudaNoseHooverThermostat.h"

#include "ApoCharmmError.h"
#include "cuda_utils.h"

#include <cmath>
#include <memory>
#include <string>

CudaNoseHooverThermostat::CudaNoseHooverThermostat(void)
    : m_Mass(), m_Position(), m_Velocity(), m_VelocityOld(), m_Force(),
      m_ForceOld(), m_Stream(nullptr) {
  m_Mass.resize(1);
  m_Position.resize(1);
  m_Velocity.resize(1);
  m_VelocityOld.resize(1);
  m_Force.resize(1);
  m_ForceOld.resize(1);

  m_Mass.setToValue(100.0);
  m_Position.setToValue(0.0);
  m_Velocity.setToValue(0.0);
  m_VelocityOld.setToValue(0.0);
  m_Force.setToValue(0.0);
  m_ForceOld.setToValue(0.0);
}

void CudaNoseHooverThermostat::setStream(std::shared_ptr<cudaStream_t> stream) {
  m_Stream = stream;
  return;
}

void CudaNoseHooverThermostat::setMass(const double mass) {
  APOCHARMM_REQUIRE(std::isfinite(mass), ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat mass must be finite; observed " +
                        std::to_string(mass));

  APOCHARMM_REQUIRE(mass >= 0.0, ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat mass must be non-negative; observed " +
                        std::to_string(mass));

  m_Mass.setToValue(mass);

  return;
}

void CudaNoseHooverThermostat::setPosition(const double position) {
  APOCHARMM_REQUIRE(std::isfinite(position),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat position must be finite; observed " +
                        std::to_string(position));

  m_Position.setToValue(position);

  return;
}

void CudaNoseHooverThermostat::setVelocity(const double velocity) {
  APOCHARMM_REQUIRE(std::isfinite(velocity),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat velocity must be finite; observed " +
                        std::to_string(velocity));

  m_Velocity.setToValue(velocity);

  return;
}

void CudaNoseHooverThermostat::setVelocityOld(const double velocityOld) {
  APOCHARMM_REQUIRE(std::isfinite(velocityOld),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Previous thermostat velocity must be finite; observed " +
                        std::to_string(velocityOld));

  m_VelocityOld.setToValue(velocityOld);

  return;
}

void CudaNoseHooverThermostat::setForce(const double force) {
  APOCHARMM_REQUIRE(std::isfinite(force), ApoCharmmErrorCode::InvalidArgument,
                    "Thermostat force must be finite; observed " +
                        std::to_string(force));

  m_Force.setToValue(force);

  return;
}

void CudaNoseHooverThermostat::setForceOld(const double forceOld) {
  APOCHARMM_REQUIRE(std::isfinite(forceOld),
                    ApoCharmmErrorCode::InvalidArgument,
                    "Previous thermostat force must be finite; observed " +
                        std::to_string(forceOld));

  m_ForceOld.setToValue(forceOld);

  return;
}

void CudaNoseHooverThermostat::reset(void) {
  m_Position.setToValue(0.0);
  m_Velocity.setToValue(0.0);
  m_VelocityOld.setToValue(0.0);
  m_Force.setToValue(0.0);
  m_ForceOld.setToValue(0.0);
  return;
}

const CudaContainer<double> &CudaNoseHooverThermostat::getMass(void) const {
  return m_Mass;
}

const CudaContainer<double> &CudaNoseHooverThermostat::getPosition(void) const {
  return m_Position;
}

const CudaContainer<double> &CudaNoseHooverThermostat::getVelocity(void) const {
  return m_Velocity;
}

const CudaContainer<double> &
CudaNoseHooverThermostat::getVelocityOld(void) const {
  return m_VelocityOld;
}

const CudaContainer<double> &CudaNoseHooverThermostat::getForce(void) const {
  return m_Force;
}

const CudaContainer<double> &CudaNoseHooverThermostat::getForceOld(void) const {
  return m_ForceOld;
}

double CudaNoseHooverThermostat::estimateMass(const double totalMass) {
  return 0.2 * totalMass;
}

void CudaNoseHooverThermostat::saveOldState(void) {
  copy_DtoD_async<double>(m_Velocity.getDeviceArray().data(),
                          m_VelocityOld.getDeviceArray().data(), 1, *m_Stream);
  copy_DtoD_async<double>(m_Force.getDeviceArray().data(),
                          m_ForceOld.getDeviceArray().data(), 1, *m_Stream);
  return;
}

__global__ static void UpdateThermostatKernel(
    double *__restrict__ force, double *__restrict__ forceOld,
    double *__restrict__ velocity, const double *__restrict__ velocityOld,
    const double *__restrict__ mass,
    const double *__restrict__ kineticEnergyEstimators,
    const double referenceKineticEnergy, const bool usingLegacyTemperature,
    const double timeStep) {
  if (threadIdx.x == 0) {
    const double kineticEnergy =
        kineticEnergyEstimators[usingLegacyTemperature ? 1 : 0];

    // A zero mass acts as an infinite one, which does not couple.
    *force =
        (*mass > 0.0)
            ? 2.0 * timeStep * (kineticEnergy - referenceKineticEnergy) / *mass
            : 0.0;

    if (*forceOld == 0.0)
      *forceOld = *force;

    *velocity = *velocityOld + 0.5 * (*force + *forceOld);
  }

  return;
}

void CudaNoseHooverThermostat::updateThermostat(
    const CudaContainer<double> &kineticEnergyEstimators,
    const double referenceKineticEnergy, const bool usingLegacyTemperature,
    const double timeStep) {
  cudaCheckLaunch(UpdateThermostatKernel<<<1, 32, 0, *m_Stream>>>(
      m_Force.getDeviceArray().data(), m_ForceOld.getDeviceArray().data(),
      m_Velocity.getDeviceArray().data(), m_VelocityOld.getDeviceArray().data(),
      m_Mass.getDeviceArray().data(),
      kineticEnergyEstimators.getDeviceArray().data(), referenceKineticEnergy,
      usingLegacyTemperature, timeStep));

  return;
}

__global__ static void UpdatePositionKernel(double *__restrict__ position,
                                            const double *__restrict__ velocity,
                                            const double *__restrict__ force,
                                            const double timeStep) {
  if (threadIdx.x == 0)
    *position += *velocity * timeStep + 0.5 * timeStep * *force;

  return;
}

void CudaNoseHooverThermostat::updatePosition(const double timeStep) {
  cudaCheckLaunch(UpdatePositionKernel<<<1, 32, 0, *m_Stream>>>(
      m_Position.getDeviceArray().data(), m_Velocity.getDeviceArray().data(),
      m_Force.getDeviceArray().data(), timeStep));

  return;
}
