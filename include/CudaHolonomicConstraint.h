// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author:  Samarjeet Prasad, James E. Gonzales II
//
// ENDLICENSE

#pragma once

#include "CudaContainer.h"
#include <memory>

class CharmmContext;

/**
 * @brief Class for holonomic constraint
 *
 */
class CudaHolonomicConstraint {
public:
  /**
   * @brief Construct a new Cuda Holonoma object
   *
   */
  CudaHolonomicConstraint(void);

public:
  void setCharmmContext(std::shared_ptr<CharmmContext> ctx);
  void setStream(std::shared_ptr<cudaStream_t> stream);

public:
  /**
   * @brief Builds the constraint lists from the context.
   *
   * Waters and SHAKE groups whose atoms are all fixed are left out. With mass
   * weighting, as in dynamics, a fixed atom gets zero inverse mass, and a
   * partly fixed water or a SHAKE group with both fixed and free hydrogens is
   * rejected: SETTLE needs three moving atoms, and the SHAKE kernels give every
   * hydrogen of a group one mass. Without mass weighting, as in minimization,
   * both are kept, because those iterations weight each atom on its own.
   *
   * @param[in] timeStep Time step of the velocity correction, in AKMA time.
   * @param[in] massWeighted Whether the lists serve the mass-weighted dynamics
   * kernels.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::NotImplemented` if
   * `massWeighted` is `true` and a water or a SHAKE group is partly fixed as
   * described above.
   */
  void setup(const double timeStep, const bool massWeighted = true);

  /**
   * @brief Constrains the context coordinates to the reference geometry.
   *
   * @param[in] coordsRef Device coordinates that supply the constraint
   * directions.
   * @param[in] adjustVelocities Whether to add the constraint displacement,
   * divided by the time step, to the context velocities. A dynamics step needs
   * that correction; a projection that is not a step forward in time, such as
   * the start-up back step, passes `false`.
   */
  void handleHolonomicConstraints(const double4 *coordsRef,
                                  const bool adjustVelocities = true);

  /**
   * @brief Constrains the context coordinates for minimization.
   *
   * Masses play no part in a minimization, so the two atoms of a violated
   * constraint move by equal amounts along its reference direction. Each sweep
   * visits the constraints in order, until a sweep moves no atom. A fixed atom
   * does not move. Waters take part in the same iteration, with SETTLE's bond
   * lengths. No velocity changes.
   *
   * @param[in] coordsRef Device coordinates that supply the constraint
   * directions.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if a group
   * does not converge within 501 sweeps.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch,
   * a copy, or the synchronization fails.
   */
  void handleUnweightedHolonomicConstraints(const double4 *coordsRef);

  /**
   * @brief Removes the force components along the holonomic constraints.
   *
   * The minimizers call this after every energy evaluation, so that their
   * steps keep the constraints. Without mass weighting, each sweep removes the
   * component of the relative force of a constraint's two atoms along their
   * bond, until each such component is below `1e-5` times the larger of the
   * relative force and 1 kcal/mol/A. The bonds are those of the current
   * context coordinates. The forces on fixed atoms stay zero.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Runtime` if a group
   * needs more than 500 sweeps, CHARMM's default `MXITER`.
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch,
   * a copy, or the synchronization fails.
   */
  void removeForceAlongHolonomicConstraints(void);

  /**
   * @brief Removes the velocity components along the holonomic constraints.
   *
   * Velocity Verlet calls this on its on-step velocities after each step's
   * second half kick and at each run start, and on the velocities it kicks by
   * half a step for its kinetic energies and its pressure. Each water and
   * SHAKE group solves its constraints together: the velocities change along
   * the group's bonds, in proportion to the inverse masses that the coordinate
   * constraints use, until the relative velocity of every constrained pair is
   * perpendicular to its bond at the current context coordinates. A group in
   * which no squared bond length would change by more than 2e-10 of its
   * constrained value in one time step keeps its velocities, so a second call
   * changes nothing. Fixed atoms keep their velocities.
   *
   * @param[in,out] velocities Device records whose `x`, `y`, and `z`
   * components are velocities in angstroms per AKMA time unit, one per context
   * atom; `w` is not read.
   *
   * @throws ApoCharmmError With code `ApoCharmmErrorCode::Cuda` if the launch
   * fails.
   */
  void removeVelocityAlongHolonomicConstraints(double4 *velocities);

private:
  void constrainWaterMolecules(const double4 *coordsRef);
  void constrainShakeAtoms(const double4 *coordsRef);
  void updateVelocities(void);

private:
  std::shared_ptr<CharmmContext> m_Context;

  CudaContainer<int4> m_SettleAtoms;
  CudaContainer<int4> m_ShakeAtoms;
  CudaContainer<float4> m_ShakeParams;
  CudaContainer<int> m_IterationLimitExceeded;

  CudaContainer<double4> m_CoordsStored;
  double m_TimeStep;

  std::shared_ptr<cudaStream_t> m_Stream;

  double mO;
  double mH;
  double mH2O;
  double mO_div_mH2O;
  double mH_div_mH2O;
  double rOHsq;
  double rHHsq;
  double ra;
  double ra_inv;
  double rb;
  double rc;
  double rc2;
};
