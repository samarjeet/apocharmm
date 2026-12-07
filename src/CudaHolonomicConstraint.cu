// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author:  Samarjeet Prasad, James E. Gonzales II
//
// ENDLICENSE

#include "CudaHolonomicConstraint.h"

#include "ApoCharmmError.h"
#include "CharmmContext.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

CudaHolonomicConstraint::CudaHolonomicConstraint(void)
    : m_Context(nullptr), m_SettleAtoms(), m_ShakeAtoms(), m_ShakeParams(),
      m_IterationLimitExceeded(1), m_CoordsStored(), m_TimeStep(-9999.9999),
      m_Stream(nullptr), mO(15.99940), mH(1.00800), mH2O(18.0154),
      mO_div_mH2O(-9999.9999), mH_div_mH2O(-9999.9999), rOHsq(0.91623184),
      rHHsq(2.29189321), ra(-9999.9999), ra_inv(-9999.9999), rb(-9999.9999),
      rc(-9999.9999), rc2(-9999.9999) {
  this->mO_div_mH2O = this->mO / this->mH2O;
  this->mH_div_mH2O = this->mH / this->mH2O;

  this->ra = this->mH_div_mH2O * std::sqrt(4.0 * this->rOHsq - this->rHHsq);
  this->ra_inv = 1.0 / this->ra;
  this->rb = this->ra * this->mO / (2.0 * this->mH);
  this->rc = std::sqrt(this->rHHsq) / 2.0;
  this->rc2 = 2.0 * this->rc;
}

void CudaHolonomicConstraint::setCharmmContext(
    std::shared_ptr<CharmmContext> ctx) {
  m_Context = ctx;
  return;
}

void CudaHolonomicConstraint::setStream(std::shared_ptr<cudaStream_t> stream) {
  m_Stream = stream;
  return;
}

void CudaHolonomicConstraint::setup(const double timeStep,
                                    const bool massWeighted) {
  if (m_Context == nullptr) {
    throw std::runtime_error("CudaHolonomicConstraint::setup(const double): No "
                             "CharmmContext was set");
  }

  const int numAtoms = m_Context->getNumAtoms();

  m_TimeStep = timeStep;
  m_CoordsStored.resize(numAtoms);

  // A fixed atom does not move: a group whose atoms are all fixed is dropped,
  // and a fixed heavy atom, or a group's hydrogens when all of them are fixed,
  // get zero inverse mass, so they take no share of a constraint correction.
  // The unweighted kernels take that share from the fixed-atom flags, so they
  // handle any mix of fixed and free atoms.
  const std::vector<int> &fixed = m_Context->getFixedAtomFlags().getHostArray();

  std::vector<int4> settleAtoms;
  for (const int4 &water : m_Context->getWaterMolecules().getHostArray()) {
    const int numFixed = fixed[water.x] + fixed[water.y] + fixed[water.z];
    if (numFixed == 3)
      continue;

    APOCHARMM_REQUIRE(
        !massWeighted || numFixed == 0, ApoCharmmErrorCode::NotImplemented,
        "SETTLE cannot constrain a partly fixed water; atoms " +
            std::to_string(water.x) + ", " + std::to_string(water.y) +
            ", and " + std::to_string(water.z) +
            " must be all fixed or all free");

    settleAtoms.push_back(water);
  }

  const std::vector<int4> &groups = m_Context->getShakeAtoms().getHostArray();
  const std::vector<float4> &params =
      m_Context->getShakeParams().getHostArray();

  std::vector<int4> shakeAtoms;
  std::vector<float4> shakeParams;
  for (std::size_t i = 0; i < groups.size(); i++) {
    const int4 group = groups[i];

    int numHydrogens = 0;
    int numFixedHydrogens = 0;
    for (const int hydrogen : {group.y, group.z, group.w}) {
      if (hydrogen != -1) {
        numHydrogens++;
        numFixedHydrogens += fixed[hydrogen];
      }
    }

    const bool heavyAtomFixed = (fixed[group.x] != 0);
    const bool hydrogensFixed = (numFixedHydrogens == numHydrogens);
    if (heavyAtomFixed && hydrogensFixed)
      continue;

    // The SHAKE kernels give every hydrogen of a group the same mass.
    APOCHARMM_REQUIRE(!massWeighted || numFixedHydrogens == 0 || hydrogensFixed,
                      ApoCharmmErrorCode::NotImplemented,
                      "SHAKE cannot constrain heavy atom " +
                          std::to_string(group.x) +
                          " with both fixed and free hydrogens");

    float4 groupParams = params[i];
    if (heavyAtomFixed)
      groupParams.x = 0.0f; // Inverse mass of the heavy atom
    if (hydrogensFixed)
      groupParams.w = 0.0f; // Inverse mass of the hydrogens

    shakeAtoms.push_back(group);
    shakeParams.push_back(groupParams);
  }

  m_SettleAtoms = settleAtoms;
  m_ShakeAtoms = shakeAtoms;
  m_ShakeParams = shakeParams;

  return;
}

void CudaHolonomicConstraint::handleHolonomicConstraints(
    const double4 *coordsRef, const bool adjustVelocities) {
  copy_DtoD_async<double4>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsStored.getDeviceArray().data(), m_Context->getNumAtoms(),
      *m_Stream);

  this->constrainWaterMolecules(coordsRef);
  this->constrainShakeAtoms(coordsRef);
  if (adjustVelocities)
    this->updateVelocities();

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}

/**
 * @brief Loads one constraint group for the minimization kernels and the
 * velocity projection.
 *
 * Groups below `numSettles` are the waters, whose three constraints have
 * SETTLE's bond lengths. The others are the SHAKE groups, whose constraints
 * join the heavy atom to each hydrogen. The constraints of a group are in the
 * order of its PSF bonds, the order in which CHARMM sweeps them. Each sweep of
 * the minimization kernels updates its values in place, so the order affects
 * their result.
 *
 * @return The number of constraints; `numAtoms` receives the number of atoms.
 */
__device__ static int LoadConstraintGroup(
    int (&atoms)[4], int &numAtoms, int2 (&pairs)[3], double (&lengthsSq)[3],
    const int group, const int4 *__restrict__ settleAtoms, const int numSettles,
    const int4 *__restrict__ shakeAtoms, const float4 *__restrict__ shakeParams,
    const double rOHsq, const double rHHsq) {
  if (group < numSettles) {
    const int4 water = settleAtoms[group];
    atoms[0] = water.x;
    atoms[1] = water.y;
    atoms[2] = water.z;
    numAtoms = 3;

    pairs[0] = make_int2(0, 1);
    pairs[1] = make_int2(0, 2);
    pairs[2] = make_int2(1, 2);
    lengthsSq[0] = rOHsq;
    lengthsSq[1] = rOHsq;
    lengthsSq[2] = rHHsq;

    return 3;
  }

  const int4 shake = shakeAtoms[group - numSettles];
  const double lengthSq =
      static_cast<double>(shakeParams[group - numSettles].z);
  const int hydrogens[3] = {shake.y, shake.z, shake.w};

  atoms[0] = shake.x;
  numAtoms = 1;
  for (int k = 0; k < 3; k++) {
    if (hydrogens[k] != -1) {
      atoms[numAtoms] = hydrogens[k];
      pairs[numAtoms - 1] = make_int2(0, numAtoms);
      lengthsSq[numAtoms - 1] = lengthSq;
      numAtoms++;
    }
  }

  return numAtoms - 1;
}

//
// SHAKE without mass weighting, for minimization. A water or a SHAKE group
// shares no atom with another group, so each thread sweeps the constraints of
// one group until a sweep moves none of its atoms; sweeping all groups
// together would leave each group in the same place.
//
__global__ static void UnweightedShakeKernel(
    int *__restrict__ iterationLimitExceeded, double4 *__restrict__ coords,
    const double4 *__restrict__ coordsRef,
    const int *__restrict__ fixedAtomFlags,
    const int4 *__restrict__ settleAtoms, const int numSettles,
    const int4 *__restrict__ shakeAtoms, const float4 *__restrict__ shakeParams,
    const int numShakes, const double rOHsq, const double rHHsq) {
  // A relative tolerance of 2e-10 on the squared bond length, and at most 501
  // sweeps. The tolerance literals here and below are single precision, as
  // CHARMM's are, so the iterations stop at the same sweep.
  constexpr double tol2 = 2.0 * static_cast<double>(1.0e-10f);
  constexpr int maxIterations = 500;

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int group = index; group < numSettles + numShakes; group += stride) {
    int atoms[4];
    int2 pairs[3];
    double lengthsSq[3];
    int numAtoms = 0;
    const int numConstraints = LoadConstraintGroup(
        atoms, numAtoms, pairs, lengthsSq, group, settleAtoms, numSettles,
        shakeAtoms, shakeParams, rOHsq, rHHsq);

    // Without mass weighting, a free atom has weight one and a fixed atom zero.
    double weights[4];
    int skip[4];
    for (int k = 0; k < numAtoms; k++) {
      weights[k] = (fixedAtomFlags[atoms[k]] != 0) ? 0.0 : 1.0;
      skip[k] = 0;
    }

    // skip: 1 for an atom moved in this sweep, 0 for one moved in the previous
    // sweep, and -1 otherwise. A constraint between two atoms at -1 is still
    // satisfied and is skipped, and the iteration ends after a sweep that
    // moves no atom.
    bool ready = false;
    for (int iteration = 0; !ready; iteration++) {
      if (iteration > maxIterations) {
        *iterationLimitExceeded = 1;
        break;
      }

      for (int c = 0; c < numConstraints; c++) {
        const int a = pairs[c].x;
        const int b = pairs[c].y;
        if (skip[a] + skip[b] == -2 || (weights[a] == 0.0 && weights[b] == 0.0))
          continue;

        const int i = atoms[a];
        const int j = atoms[b];
        const double toler = lengthsSq[c];

        const double xpij = coords[i].x - coords[j].x;
        const double ypij = coords[i].y - coords[j].y;
        const double zpij = coords[i].z - coords[j].z;
        const double diff = toler - xpij * xpij - ypij * ypij - zpij * zpij;
        if (fabs(diff) < toler * tol2)
          continue;

        double xij = coordsRef[i].x - coordsRef[j].x;
        double yij = coordsRef[i].y - coordsRef[j].y;
        double zij = coordsRef[i].z - coordsRef[j].z;
        double rrpr = xij * xpij + yij * ypij + zij * zpij;

        // A reference direction nearly perpendicular to the bond, or pointing
        // against it, is replaced by the bond itself, scaled to the constraint
        // length.
        if (rrpr < toler * static_cast<double>(1.0e-6f)) {
          const double scale = sqrt(toler / (toler - diff));
          xij = xpij * scale;
          yij = ypij * scale;
          zij = zpij * scale;
          rrpr = xij * xpij + yij * ypij + zij * zpij;
        }

        const double acor = diff / (rrpr * (weights[a] + weights[b]) * 2.0);
        xij *= acor;
        yij *= acor;
        zij *= acor;

        coords[i].x += xij * weights[a];
        coords[i].y += yij * weights[a];
        coords[i].z += zij * weights[a];
        coords[j].x -= xij * weights[b];
        coords[j].y -= yij * weights[b];
        coords[j].z -= zij * weights[b];

        skip[a] = 1;
        skip[b] = 1;
      }

      ready = true;
      for (int k = 0; k < numAtoms; k++) {
        if (skip[k] >= 0)
          skip[k]--;
        ready = ready && skip[k] == -1;
      }
    }
  }

  return;
}

//
// Removes the force components along the constraints, without mass
// weighting, one group per thread like UnweightedShakeKernel.
//
__global__ static void RemoveForceAlongConstraintsKernel(
    int *__restrict__ iterationLimitExceeded, double *__restrict__ forces,
    const int forceStride, const double4 *__restrict__ coords,
    const int *__restrict__ fixedAtomFlags,
    const int4 *__restrict__ settleAtoms, const int numSettles,
    const int4 *__restrict__ shakeAtoms, const float4 *__restrict__ shakeParams,
    const int numShakes, const double rOHsq, const double rHHsq) {
  // The force component along a bond must fall below 1e-5 times the larger of
  // the relative force and 1 kcal/mol/A, within at most 501 sweeps. The literal
  // is single precision, like those of UnweightedShakeKernel.
  constexpr double tolerance = static_cast<double>(1.0e-5f);
  constexpr int maxIterations = 500;

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int group = index; group < numSettles + numShakes; group += stride) {
    int atoms[4];
    int2 pairs[3];
    double lengthsSq[3];
    int numAtoms = 0;
    const int numConstraints = LoadConstraintGroup(
        atoms, numAtoms, pairs, lengthsSq, group, settleAtoms, numSettles,
        shakeAtoms, shakeParams, rOHsq, rHHsq);

    double weights[4];
    int skip[4];
    for (int k = 0; k < numAtoms; k++) {
      weights[k] = (fixedAtomFlags[atoms[k]] != 0) ? 0.0 : 1.0;
      skip[k] = 0;
    }

    bool ready = false;
    for (int iteration = 0; !ready; iteration++) {
      if (iteration > maxIterations) {
        *iterationLimitExceeded = 1;
        break;
      }

      for (int c = 0; c < numConstraints; c++) {
        const int a = pairs[c].x;
        const int b = pairs[c].y;
        if (skip[a] + skip[b] == -2)
          continue;

        const int i = atoms[a];
        const int j = atoms[b];

        const double xpij = forces[0 * forceStride + i] * weights[a] -
                            forces[0 * forceStride + j] * weights[b];
        const double ypij = forces[1 * forceStride + i] * weights[a] -
                            forces[1 * forceStride + j] * weights[b];
        const double zpij = forces[2 * forceStride + i] * weights[a] -
                            forces[2 * forceStride + j] * weights[b];

        double acor = xpij * xpij + ypij * ypij + zpij * zpij;
        if (acor < 1.0)
          acor = 1.0;

        const double xij = coords[i].x - coords[j].x;
        const double yij = coords[i].y - coords[j].y;
        const double zij = coords[i].z - coords[j].z;
        const double diff = xij * xij + yij * yij + zij * zij;
        const double rrpr = xij * xpij + yij * ypij + zij * zpij;
        if (fabs(rrpr) < sqrt(diff * acor) * tolerance)
          continue;

        acor = -rrpr / (diff * (weights[a] + weights[b]));

        // A fixed atom has weight zero, so its force stays zero.
        forces[0 * forceStride + i] += weights[a] * (xij * acor);
        forces[1 * forceStride + i] += weights[a] * (yij * acor);
        forces[2 * forceStride + i] += weights[a] * (zij * acor);
        forces[0 * forceStride + j] -= weights[b] * (xij * acor);
        forces[1 * forceStride + j] -= weights[b] * (yij * acor);
        forces[2 * forceStride + j] -= weights[b] * (zij * acor);

        skip[a] = 1;
        skip[b] = 1;
      }

      ready = true;
      for (int k = 0; k < numAtoms; k++) {
        if (skip[k] >= 0)
          skip[k]--;
        ready = ready && skip[k] == -1;
      }
    }
  }

  return;
}

void CudaHolonomicConstraint::handleUnweightedHolonomicConstraints(
    const double4 *coordsRef) {
  const int numSettles = static_cast<int>(m_SettleAtoms.size());
  const int numShakes = static_cast<int>(m_ShakeAtoms.size());
  if (numSettles + numShakes == 0)
    return;

  m_IterationLimitExceeded.set(0);

  constexpr int numThreads = 128;
  const int numBlocks = (numSettles + numShakes + numThreads - 1) / numThreads;

  cudaCheckLaunch(
      UnweightedShakeKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_IterationLimitExceeded.getDeviceArray().data(),
          m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
          coordsRef, m_Context->getFixedAtomFlags().getDeviceArray().data(),
          m_SettleAtoms.getDeviceArray().data(), numSettles,
          m_ShakeAtoms.getDeviceArray().data(),
          m_ShakeParams.getDeviceArray().data(), numShakes, this->rOHsq,
          this->rHHsq));

  m_IterationLimitExceeded.transferToHost(*m_Stream);

  APOCHARMM_REQUIRE(
      m_IterationLimitExceeded[0] == 0, ApoCharmmErrorCode::Runtime,
      "Coordinate resetting was not accomplished in 500 SHAKE iterations");

  return;
}

void CudaHolonomicConstraint::removeForceAlongHolonomicConstraints(void) {
  const int numSettles = static_cast<int>(m_SettleAtoms.size());
  const int numShakes = static_cast<int>(m_ShakeAtoms.size());
  if (numSettles + numShakes == 0)
    return;

  m_IterationLimitExceeded.set(0);

  constexpr int numThreads = 128;
  const int numBlocks = (numSettles + numShakes + numThreads - 1) / numThreads;

  cudaCheckLaunch(RemoveForceAlongConstraintsKernel<<<numBlocks, numThreads, 0,
                                                      *m_Stream>>>(
      m_IterationLimitExceeded.getDeviceArray().data(),
      m_Context->getForces()->xyz(), m_Context->getForceStride(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_Context->getFixedAtomFlags().getDeviceArray().data(),
      m_SettleAtoms.getDeviceArray().data(), numSettles,
      m_ShakeAtoms.getDeviceArray().data(),
      m_ShakeParams.getDeviceArray().data(), numShakes, this->rOHsq,
      this->rHHsq));

  m_IterationLimitExceeded.transferToHost(*m_Stream);

  APOCHARMM_REQUIRE(
      m_IterationLimitExceeded[0] == 0, ApoCharmmErrorCode::Runtime,
      "Force resetting was not accomplished in 500 SHAKE iterations");

  return;
}

//
// Removes the velocity components along the constraints, one group per thread
// like UnweightedShakeKernel. Each atom's velocity changes along the bonds of
// its group in proportion to its inverse mass, and the group's constraints are
// solved together: with the bond vectors r_c and the relative velocities v_c of
// the constrained pairs, the multipliers solve sum_d A_cd mu_d = -r_c . v_c,
// where A_cd is r_c . r_d times the inverse masses of the atoms that the two
// bonds share, with a minus sign for an atom at opposite ends of them.
//
__global__ static void RemoveVelocityAlongConstraintsKernel(
    double4 *__restrict__ velocities, const double4 *__restrict__ coords,
    const int4 *__restrict__ settleAtoms, const int numSettles,
    const int4 *__restrict__ shakeAtoms, const float4 *__restrict__ shakeParams,
    const int numShakes, const double invMassO, const double invMassH,
    const double rOHsq, const double rHHsq, const double timeStep) {
  // A bond counts as satisfied while its squared length would change by less
  // than 2e-10 of the constrained value in one time step, CHARMM's tolerance
  // for this correction. The literal is single precision, as above.
  constexpr double tolerance = 2.0 * static_cast<double>(1.0e-10f);

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int group = index; group < numSettles + numShakes; group += stride) {
    int atoms[4];
    int2 pairs[3];
    double lengthsSq[3];
    int numAtoms = 0;
    const int numConstraints = LoadConstraintGroup(
        atoms, numAtoms, pairs, lengthsSq, group, settleAtoms, numSettles,
        shakeAtoms, shakeParams, rOHsq, rHHsq);

    // The inverse masses of the coordinate constraints: SETTLE's water masses,
    // or those of the SHAKE group, which are zero for fixed atoms.
    double weights[4];
    if (group < numSettles) {
      weights[0] = invMassO;
      weights[1] = invMassH;
      weights[2] = invMassH;
    } else {
      const float4 params = shakeParams[group - numSettles];
      weights[0] = static_cast<double>(params.x);
      for (int k = 1; k < numAtoms; k++)
        weights[k] = static_cast<double>(params.w);
    }

    // The multipliers start as the right-hand sides.
    double3 bonds[3];
    double multipliers[3];
    bool satisfied = true;
    for (int c = 0; c < numConstraints; c++) {
      const int i = atoms[pairs[c].x];
      const int j = atoms[pairs[c].y];
      bonds[c] =
          make_double3(coords[i].x - coords[j].x, coords[i].y - coords[j].y,
                       coords[i].z - coords[j].z);
      multipliers[c] = -(bonds[c].x * (velocities[i].x - velocities[j].x) +
                         bonds[c].y * (velocities[i].y - velocities[j].y) +
                         bonds[c].z * (velocities[i].z - velocities[j].z));
      satisfied = satisfied && fabs(2.0 * multipliers[c]) * timeStep <
                                   lengthsSq[c] * tolerance;
    }
    if (satisfied)
      continue;

    double matrix[3][3];
    for (int c = 0; c < numConstraints; c++) {
      for (int d = 0; d < numConstraints; d++) {
        double weight = 0.0;
        if (pairs[c].x == pairs[d].x)
          weight += weights[pairs[c].x];
        if (pairs[c].x == pairs[d].y)
          weight -= weights[pairs[c].x];
        if (pairs[c].y == pairs[d].x)
          weight -= weights[pairs[c].y];
        if (pairs[c].y == pairs[d].y)
          weight += weights[pairs[c].y];
        matrix[c][d] =
            weight * (bonds[c].x * bonds[d].x + bonds[c].y * bonds[d].y +
                      bonds[c].z * bonds[d].z);
      }
    }

    // Gaussian elimination without pivoting, which the symmetric positive
    // definite matrix allows.
    for (int k = 0; k < numConstraints; k++) {
      for (int c = k + 1; c < numConstraints; c++) {
        const double factor = matrix[c][k] / matrix[k][k];
        for (int d = k; d < numConstraints; d++)
          matrix[c][d] -= factor * matrix[k][d];
        multipliers[c] -= factor * multipliers[k];
      }
    }
    for (int k = numConstraints - 1; k >= 0; k--) {
      for (int d = k + 1; d < numConstraints; d++)
        multipliers[k] -= matrix[k][d] * multipliers[d];
      multipliers[k] /= matrix[k][k];
    }

    for (int c = 0; c < numConstraints; c++) {
      const int a = pairs[c].x;
      const int b = pairs[c].y;
      const double factorA = weights[a] * multipliers[c];
      const double factorB = weights[b] * multipliers[c];
      velocities[atoms[a]].x += factorA * bonds[c].x;
      velocities[atoms[a]].y += factorA * bonds[c].y;
      velocities[atoms[a]].z += factorA * bonds[c].z;
      velocities[atoms[b]].x -= factorB * bonds[c].x;
      velocities[atoms[b]].y -= factorB * bonds[c].y;
      velocities[atoms[b]].z -= factorB * bonds[c].z;
    }
  }

  return;
}

void CudaHolonomicConstraint::removeVelocityAlongHolonomicConstraints(
    double4 *velocities) {
  const int numSettles = static_cast<int>(m_SettleAtoms.size());
  const int numShakes = static_cast<int>(m_ShakeAtoms.size());
  if (numSettles + numShakes == 0)
    return;

  constexpr int numThreads = 128;
  const int numBlocks = (numSettles + numShakes + numThreads - 1) / numThreads;

  cudaCheckLaunch(RemoveVelocityAlongConstraintsKernel<<<numBlocks, numThreads,
                                                         0, *m_Stream>>>(
      velocities, m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_SettleAtoms.getDeviceArray().data(), numSettles,
      m_ShakeAtoms.getDeviceArray().data(),
      m_ShakeParams.getDeviceArray().data(), numShakes, 1.0 / this->mO,
      1.0 / this->mH, this->rOHsq, this->rHHsq, m_TimeStep));

  return;
}

//
// Each thread handles one water molecule
//
__global__ static void
SettleKernel(double4 *__restrict__ xyzq, const double4 *__restrict__ xyzq0,
             const int4 *__restrict__ settleAtoms, const int numSettles,
             const double mO_div_mH2O, const double mH_div_mH2O,
             const double ra, const double ra_inv, const double rb,
             const double rc, const double rc2) {
  const int index = blockDim.x * blockIdx.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numSettles; i += stride) {
    const int iatom = settleAtoms[i].x;
    const int jatom = settleAtoms[i].y;
    const int katom = settleAtoms[i].z;

    const double x1 = xyzq0[iatom].x;
    const double y1 = xyzq0[iatom].y;
    const double z1 = xyzq0[iatom].z;
    const double x2 = xyzq0[jatom].x;
    const double y2 = xyzq0[jatom].y;
    const double z2 = xyzq0[jatom].z;
    const double x3 = xyzq0[katom].x;
    const double y3 = xyzq0[katom].y;
    const double z3 = xyzq0[katom].z;

    // Convert to primed coordinates
    const double xp1 = xyzq[iatom].x;
    const double yp1 = xyzq[iatom].y;
    const double zp1 = xyzq[iatom].z;
    const double xp2 = xyzq[jatom].x;
    const double yp2 = xyzq[jatom].y;
    const double zp2 = xyzq[jatom].z;
    const double xp3 = xyzq[katom].x;
    const double yp3 = xyzq[katom].y;
    const double zp3 = xyzq[katom].z;

    // Calculate the center of mass for (x1, y1, z1)
    const double xcm = xp1 * mO_div_mH2O + (xp2 + xp3) * mH_div_mH2O;
    const double ycm = yp1 * mO_div_mH2O + (yp2 + yp3) * mH_div_mH2O;
    const double zcm = zp1 * mO_div_mH2O + (zp2 + zp3) * mH_div_mH2O;

    const double xa1 = xp1 - xcm;
    const double ya1 = yp1 - ycm;
    const double za1 = zp1 - zcm;
    const double xb1 = xp2 - xcm;
    const double yb1 = yp2 - ycm;
    const double zb1 = zp2 - zcm;
    const double xc1 = xp3 - xcm;
    const double yc1 = yp3 - ycm;
    const double zc1 = zp3 - zcm;

    const double xb0 = x2 - x1;
    const double yb0 = y2 - y1;
    const double zb0 = z2 - z1;
    const double xc0 = x3 - x1;
    const double yc0 = y3 - y1;
    const double zc0 = z3 - z1;

    const double xakszd = yb0 * zc0 - zb0 * yc0;
    const double yakszd = zb0 * xc0 - xb0 * zc0;
    const double zakszd = xb0 * yc0 - yb0 * xc0;
    const double xaksxd = ya1 * zakszd - za1 * yakszd;
    const double yaksxd = za1 * xakszd - xa1 * zakszd;
    const double zaksxd = xa1 * yakszd - ya1 * xakszd;
    const double xaksyd = yakszd * zaksxd - zakszd * yaksxd;
    const double yaksyd = zakszd * xaksxd - xakszd * zaksxd;
    const double zaksyd = xakszd * yaksxd - yakszd * xaksxd;

    const double axlng_inv =
        1.0 / sqrt(xaksxd * xaksxd + yaksxd * yaksxd + zaksxd * zaksxd);
    const double aylng_inv =
        1.0 / sqrt(xaksyd * xaksyd + yaksyd * yaksyd + zaksyd * zaksyd);
    const double azlng_inv =
        1.0 / sqrt(xakszd * xakszd + yakszd * yakszd + zakszd * zakszd);

    const double trans11 = xaksxd * axlng_inv;
    const double trans21 = yaksxd * axlng_inv;
    const double trans31 = zaksxd * axlng_inv;
    const double trans12 = xaksyd * aylng_inv;
    const double trans22 = yaksyd * aylng_inv;
    const double trans32 = zaksyd * aylng_inv;
    const double trans13 = xakszd * azlng_inv;
    const double trans23 = yakszd * azlng_inv;
    const double trans33 = zakszd * azlng_inv;

    // Calculate necessary primed coordinates
    const double xb0p = trans11 * xb0 + trans21 * yb0 + trans31 * zb0;
    const double yb0p = trans12 * xb0 + trans22 * yb0 + trans32 * zb0;
    const double xc0p = trans11 * xc0 + trans21 * yc0 + trans31 * zc0;
    const double yc0p = trans12 * xc0 + trans22 * yc0 + trans32 * zc0;
    const double za1p = trans13 * xa1 + trans23 * ya1 + trans33 * za1;
    const double xb1p = trans11 * xb1 + trans21 * yb1 + trans31 * zb1;
    const double yb1p = trans12 * xb1 + trans22 * yb1 + trans32 * zb1;
    const double zb1p = trans13 * xb1 + trans23 * yb1 + trans33 * zb1;
    const double xc1p = trans11 * xc1 + trans21 * yc1 + trans31 * zc1;
    const double yc1p = trans12 * xc1 + trans22 * yc1 + trans32 * zc1;
    const double zc1p = trans13 * xc1 + trans23 * yc1 + trans33 * zc1;

    // Calculate rotation angles
    const double sinphi = za1p * ra_inv;
    const double cosphi = sqrt(1.0 - sinphi * sinphi);
    const double sinpsi = (zb1p - zc1p) / (rc2 * cosphi);
    const double cospsi = sqrt(1.0 - sinpsi * sinpsi);

    const double ya2p = ra * cosphi;
    const double xb2p = -rc * cospsi;
    const double yb2p = -rb * cosphi - rc * sinpsi * sinphi;
    const double yc2p = -rb * cosphi + rc * sinpsi * sinphi;

    const double alpha = (xb2p * (xb0p - xc0p) + yb0p * yb2p + yc0p * yc2p);
    const double beta = (xb2p * (yc0p - yb0p) + xb0p * yb2p + xc0p * yc2p);
    const double gamma = xb0p * yb1p - xb1p * yb0p + xc0p * yc1p - xc1p * yc0p;

    const double alpha_beta = alpha * alpha + beta * beta;
    const double sintheta =
        (alpha * gamma - beta * sqrt(alpha_beta - gamma * gamma)) / alpha_beta;
    const double costheta = sqrt(1.0 - sintheta * sintheta);

    const double xa3p = -ya2p * sintheta;
    const double ya3p = ya2p * costheta;
    const double za3p = za1p;
    const double xb3p = xb2p * costheta - yb2p * sintheta;
    const double yb3p = xb2p * sintheta + yb2p * costheta;
    const double zb3p = zb1p;
    const double xc3p = -xb2p * costheta - yc2p * sintheta;
    const double yc3p = -xb2p * sintheta + yc2p * costheta;
    const double zc3p = zc1p;

    xyzq[iatom].x = xcm + trans11 * xa3p + trans12 * ya3p + trans13 * za3p;
    xyzq[iatom].y = ycm + trans21 * xa3p + trans22 * ya3p + trans23 * za3p;
    xyzq[iatom].z = zcm + trans31 * xa3p + trans32 * ya3p + trans33 * za3p;
    xyzq[jatom].x = xcm + trans11 * xb3p + trans12 * yb3p + trans13 * zb3p;
    xyzq[jatom].y = ycm + trans21 * xb3p + trans22 * yb3p + trans23 * zb3p;
    xyzq[jatom].z = zcm + trans31 * xb3p + trans32 * yb3p + trans33 * zb3p;
    xyzq[katom].x = xcm + trans11 * xc3p + trans12 * yc3p + trans13 * zc3p;
    xyzq[katom].y = ycm + trans21 * xc3p + trans22 * yc3p + trans23 * zc3p;
    xyzq[katom].z = zcm + trans31 * xc3p + trans32 * yc3p + trans33 * zc3p;
  }

  return;
}

void CudaHolonomicConstraint::constrainWaterMolecules(
    const double4 *coordsRef) {
  double4 *coords =
      m_Context->getCoordinatesChargesDP().getDeviceArray().data();

  if (m_SettleAtoms.size() > 0) {
    constexpr int numThreads = 128;
    const int numBlocks =
        (static_cast<int>(m_SettleAtoms.size()) + numThreads - 1) / numThreads;

    SettleKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
        coords, coordsRef, m_SettleAtoms.getDeviceArray().data(),
        static_cast<int>(m_SettleAtoms.size()), this->mO_div_mH2O,
        this->mH_div_mH2O, this->ra, this->ra_inv, this->rb, this->rc,
        this->rc2);
  }

  return;
}

__global__ static void Shake2Kernel(double4 *__restrict__ coords,
                                    const double4 *__restrict__ coordsRef,
                                    const int4 *__restrict__ shakeAtoms,
                                    const float4 *__restrict__ shakeParams,
                                    const int numShakes) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numShakes; i += stride) {
    const int4 atoms = shakeAtoms[i];
    if ((atoms.z == -1) && (atoms.w == -1)) {
      const float4 params = shakeParams[i];
      const double imass = static_cast<double>(params.x);
      const double jmass = static_cast<double>(params.w);
      const double bijsq = static_cast<double>(params.z);

      const double xpij = coords[atoms.x].x - coords[atoms.y].x;
      const double ypij = coords[atoms.x].y - coords[atoms.y].y;
      const double zpij = coords[atoms.x].z - coords[atoms.y].z;

      const double xrij = coordsRef[atoms.x].x - coordsRef[atoms.y].x;
      const double yrij = coordsRef[atoms.x].y - coordsRef[atoms.y].y;
      const double zrij = coordsRef[atoms.x].z - coordsRef[atoms.y].z;

      const double pijpijsq = xpij * xpij + ypij * ypij + zpij * zpij;
      const double rijrijsq = xrij * xrij + yrij * yrij + zrij * zrij;
      const double rijpijsq = xrij * xpij + yrij * ypij + zrij * zpij;
      const double dijsq = bijsq - pijpijsq;
      const double lambda =
          (-rijpijsq + sqrt(rijpijsq * rijpijsq + rijrijsq * dijsq)) /
          (rijrijsq * (imass + jmass));

      coords[atoms.x].x += imass * lambda * xrij;
      coords[atoms.x].y += imass * lambda * yrij;
      coords[atoms.x].z += imass * lambda * zrij;
      coords[atoms.y].x -= jmass * lambda * xrij;
      coords[atoms.y].y -= jmass * lambda * yrij;
      coords[atoms.y].z -= jmass * lambda * zrij;
    }
  }

  return;
}

__global__ static void Shake3Kernel(double4 *__restrict__ coords,
                                    const double4 *__restrict__ coordsRef,
                                    const int4 *__restrict__ shakeAtoms,
                                    const float4 *__restrict__ shakeParams,
                                    const int numShakes) {
  constexpr int MAX_ITER = 25;
  constexpr double TOL = 1e-5;

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numShakes; i += stride) {
    const int4 atoms = shakeAtoms[i];
    if ((atoms.z != -1) && (atoms.w == -1)) {
      const float4 params = shakeParams[i];
      const double imass = static_cast<double>(params.x);
      const double jmass = static_cast<double>(params.w);
      const double kmass = jmass;
      const double ijmass = imass + jmass;
      const double ikmass = imass + kmass;
      const double bijsq = static_cast<double>(params.z);
      const double biksq = bijsq;

      const double xpij = coords[atoms.x].x - coords[atoms.y].x;
      const double ypij = coords[atoms.x].y - coords[atoms.y].y;
      const double zpij = coords[atoms.x].z - coords[atoms.y].z;
      const double xpik = coords[atoms.x].x - coords[atoms.z].x;
      const double ypik = coords[atoms.x].y - coords[atoms.z].y;
      const double zpik = coords[atoms.x].z - coords[atoms.z].z;

      const double xrij = coordsRef[atoms.x].x - coordsRef[atoms.y].x;
      const double yrij = coordsRef[atoms.x].y - coordsRef[atoms.y].y;
      const double zrij = coordsRef[atoms.x].z - coordsRef[atoms.y].z;
      const double xrik = coordsRef[atoms.x].x - coordsRef[atoms.z].x;
      const double yrik = coordsRef[atoms.x].y - coordsRef[atoms.z].y;
      const double zrik = coordsRef[atoms.x].z - coordsRef[atoms.z].z;

      const double pijpijsq = xpij * xpij + ypij * ypij + zpij * zpij;
      const double pikpiksq = xpik * xpik + ypik * ypik + zpik * zpik;
      const double rijrijsq = xrij * xrij + yrij * yrij + zrij * zrij;
      const double rikriksq = xrik * xrik + yrik * yrik + zrik * zrik;
      const double rijriksq = xrij * xrik + yrij * yrik + zrij * zrik;

      const double rijpijsq = xrij * xpij + yrij * ypij + zrij * zpij;
      const double rijpiksq = xrij * xpik + yrij * ypik + zrij * zpik;
      const double rikpijsq = xrik * xpij + yrik * ypij + zrik * zpij;
      const double rikpiksq = xrik * xpik + yrik * ypik + zrik * zpik;

      const double dijsq = bijsq - pijpijsq;
      const double diksq = biksq - pikpiksq;

      const double dinv = 0.5 / (rijpijsq * rikpiksq * ijmass * ikmass -
                                 rijpiksq * rikpijsq * imass * imass);
      const double acorr1 = ijmass * ijmass * rijrijsq;
      const double acorr2 = 2.0 * ijmass * imass * rijriksq;
      const double acorr3 = imass * imass * rikriksq;
      const double acorr4 = imass * imass * rijrijsq;
      const double acorr5 = 2.0 * ikmass * imass * rijriksq;
      const double acorr6 = ikmass * ikmass * rikriksq;

      double a120 = 0.0, a130 = 0.0;
      double a12 =
          dinv * (rikpiksq * ikmass * dijsq - rikpijsq * imass * diksq);
      double a13 =
          dinv * (rijpijsq * ijmass * diksq - rijpiksq * imass * dijsq);
      for (int ITER = 0; ITER < MAX_ITER; ITER++) {
        a120 = a12;
        a130 = a13;

        const double a12corr =
            acorr1 * a12 * a12 + acorr2 * a12 * a13 + acorr3 * a13 * a13;
        const double a13corr =
            acorr4 * a12 * a12 + acorr5 * a12 * a13 + acorr6 * a13 * a13;

        a12 = dinv * (rikpiksq * ikmass * (dijsq - a12corr) -
                      rikpijsq * imass * (diksq - a13corr));
        a13 = dinv * (rijpijsq * ijmass * (diksq - a13corr) -
                      rijpiksq * imass * (dijsq - a12corr));

        if ((abs(a120 - a12) < TOL) && (abs(a130 - a13) < TOL))
          break;
      }

      coords[atoms.x].x += imass * (a12 * xrij + a13 * xrik);
      coords[atoms.x].y += imass * (a12 * yrij + a13 * yrik);
      coords[atoms.x].z += imass * (a12 * zrij + a13 * zrik);

      coords[atoms.y].x -= jmass * a12 * xrij;
      coords[atoms.y].y -= jmass * a12 * yrij;
      coords[atoms.y].z -= jmass * a12 * zrij;

      coords[atoms.z].x -= kmass * a13 * xrik;
      coords[atoms.z].y -= kmass * a13 * yrik;
      coords[atoms.z].z -= kmass * a13 * zrik;
    }
  }

  return;
}

__global__ static void Shake4Kernel(double4 *__restrict__ coords,
                                    const double4 *__restrict__ coordsRef,
                                    const int4 *__restrict__ shakeAtoms,
                                    const float4 *__restrict__ shakeParams,
                                    const int numShakes) {
  constexpr int MAX_ITER = 25;
  constexpr double TOL = 1e-5;

  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numShakes; i += stride) {
    const int4 atoms = shakeAtoms[i];
    if (atoms.w != -1) {
      const float4 params = shakeParams[i];
      const double imass = static_cast<double>(params.x);
      const double jmass = static_cast<double>(params.w);
      const double kmass = jmass;
      const double lmass = jmass;
      const double ijmass = imass + jmass;
      const double ikmass = imass + kmass;
      const double ilmass = imass + lmass;
      const double bijsq = static_cast<double>(params.z);
      const double biksq = bijsq;
      const double bilsq = bijsq;

      const double xpij = coords[atoms.x].x - coords[atoms.y].x;
      const double ypij = coords[atoms.x].y - coords[atoms.y].y;
      const double zpij = coords[atoms.x].z - coords[atoms.y].z;
      const double xpik = coords[atoms.x].x - coords[atoms.z].x;
      const double ypik = coords[atoms.x].y - coords[atoms.z].y;
      const double zpik = coords[atoms.x].z - coords[atoms.z].z;
      const double xpil = coords[atoms.x].x - coords[atoms.w].x;
      const double ypil = coords[atoms.x].y - coords[atoms.w].y;
      const double zpil = coords[atoms.x].z - coords[atoms.w].z;

      const double xrij = coordsRef[atoms.x].x - coordsRef[atoms.y].x;
      const double yrij = coordsRef[atoms.x].y - coordsRef[atoms.y].y;
      const double zrij = coordsRef[atoms.x].z - coordsRef[atoms.y].z;
      const double xrik = coordsRef[atoms.x].x - coordsRef[atoms.z].x;
      const double yrik = coordsRef[atoms.x].y - coordsRef[atoms.z].y;
      const double zrik = coordsRef[atoms.x].z - coordsRef[atoms.z].z;
      const double xril = coordsRef[atoms.x].x - coordsRef[atoms.w].x;
      const double yril = coordsRef[atoms.x].y - coordsRef[atoms.w].y;
      const double zril = coordsRef[atoms.x].z - coordsRef[atoms.w].z;

      const double pijpijsq = xpij * xpij + ypij * ypij + zpij * zpij;
      const double pikpiksq = xpik * xpik + ypik * ypik + zpik * zpik;
      const double pilpilsq = xpil * xpil + ypil * ypil + zpil * zpil;
      const double rijrijsq = xrij * xrij + yrij * yrij + zrij * zrij;
      const double rijriksq = xrij * xrik + yrij * yrik + zrij * zrik;
      const double rijrilsq = xrij * xril + yrij * yril + zrij * zril;
      const double rikriksq = xrik * xrik + yrik * yrik + zrik * zrik;
      const double rikrilsq = xrik * xril + yrik * yril + zrik * zril;
      const double rilrilsq = xril * xril + yril * yril + zril * zril;

      const double rijpijsq = xrij * xpij + yrij * ypij + zrij * zpij;
      const double rijpiksq = xrij * xpik + yrij * ypik + zrij * zpik;
      const double rijpilsq = xrij * xpil + yrij * ypil + zrij * zpil;
      const double rikpijsq = xrik * xpij + yrik * ypij + zrik * zpij;
      const double rikpiksq = xrik * xpik + yrik * ypik + zrik * zpik;
      const double rikpilsq = xrik * xpil + yrik * ypil + zrik * zpil;
      const double rilpijsq = xril * xpij + yril * ypij + zril * zpij;
      const double rilpiksq = xril * xpik + yril * ypik + zril * zpik;
      const double rilpilsq = xril * xpil + yril * ypil + zril * zpil;

      const double dijsq = bijsq - pijpijsq;
      const double diksq = biksq - pikpiksq;
      const double dilsq = bilsq - pilpilsq;

      const double d1 = ikmass * ilmass * rikpiksq * rilpilsq -
                        imass * imass * rikpilsq * rilpiksq;
      const double d2 = imass * ilmass * rikpijsq * rilpilsq -
                        imass * imass * rikpilsq * rilpijsq;
      const double d3 = imass * imass * rikpijsq * rilpiksq -
                        ikmass * imass * rikpiksq * rilpijsq;
      const double d4 = imass * ilmass * rijpiksq * rilpilsq -
                        imass * imass * rijpilsq * rilpiksq;
      const double d5 = ijmass * ilmass * rijpijsq * rilpilsq -
                        imass * imass * rijpilsq * rilpijsq;
      const double d6 = ijmass * imass * rijpijsq * rilpiksq -
                        imass * imass * rijpiksq * rilpijsq;
      const double d7 = imass * imass * rijpiksq * rikpilsq -
                        imass * ikmass * rijpilsq * rikpiksq;
      const double d8 = ijmass * imass * rijpijsq * rikpilsq -
                        imass * imass * rijpilsq * rikpijsq;
      const double d9 = ijmass * ikmass * rijpijsq * rikpiksq -
                        imass * imass * rijpiksq * rikpijsq;
      const double dinv = 0.5 / (rijpijsq * ijmass * d1 -
                                 rijpiksq * imass * d2 + rijpilsq * imass * d3);
      const double acorr1 = ijmass * ijmass * rijrijsq;
      const double acorr2 = 2.0 * ijmass * imass * rijriksq;
      const double acorr3 = imass * imass * rikriksq;
      const double acorr4 = imass * imass * rijrijsq;
      const double acorr5 = 2.0 * ikmass * imass * rijriksq;
      const double acorr6 = ikmass * ikmass * rikriksq;
      const double acorr7 = 2.0 * ijmass * imass * rijrilsq;
      const double acorr8 = 2.0 * imass * imass * rikrilsq;
      const double acorr9 = imass * imass * rilrilsq;
      const double acorr10 = 2.0 * imass * imass * rijrilsq;
      const double acorr11 = 2.0 * imass * ikmass * rikrilsq;
      const double acorr12 = 2.0 * imass * imass * rijriksq;
      const double acorr13 = 2.0 * imass * ilmass * rijrilsq;
      const double acorr14 = 2.0 * imass * ilmass * rikrilsq;
      const double acorr15 = ilmass * ilmass * rilrilsq;

      double a12 = dinv * (d1 * dijsq - d2 * diksq + d3 * dilsq);
      double a13 = dinv * (-d4 * dijsq + d5 * diksq - d6 * dilsq);
      double a14 = dinv * (d7 * dijsq - d8 * diksq + d9 * dilsq);
      double a120 = 0.0, a130 = 0.0, a140 = 0.0;
      for (int ITER = 0; ITER < MAX_ITER; ITER++) {
        a120 = a12;
        a130 = a13;
        a140 = a14;

        const double a12corr = acorr1 * a12 * a12 + acorr2 * a12 * a13 +
                               acorr3 * a13 * a13 + acorr7 * a12 * a14 +
                               acorr8 * a13 * a14 + acorr9 * a14 * a14;
        const double a13corr = acorr4 * a12 * a12 + acorr5 * a12 * a13 +
                               acorr6 * a13 * a13 + acorr10 * a12 * a14 +
                               acorr11 * a13 * a14 + acorr9 * a14 * a14;
        const double a14corr = acorr4 * a12 * a12 + acorr12 * a12 * a13 +
                               acorr3 * a13 * a13 + acorr13 * a12 * a14 +
                               acorr14 * a13 * a14 + acorr15 * a14 * a14;

        a12 = dinv * (d1 * (dijsq - a12corr) - d2 * (diksq - a13corr) +
                      d3 * (dilsq - a14corr));
        a13 = dinv * (-d4 * (dijsq - a12corr) + d5 * (diksq - a13corr) -
                      d6 * (dilsq - a14corr));
        a14 = dinv * (d7 * (dijsq - a12corr) - d8 * (diksq - a13corr) +
                      d9 * (dilsq - a14corr));

        if ((abs(a120 - a12) < TOL) && (abs(a130 - a13) < TOL) &&
            (abs(a140 - a14) < TOL))
          break;
      }

      coords[atoms.x].x += imass * (a12 * xrij + a13 * xrik + a14 * xril);
      coords[atoms.x].y += imass * (a12 * yrij + a13 * yrik + a14 * yril);
      coords[atoms.x].z += imass * (a12 * zrij + a13 * zrik + a14 * zril);

      coords[atoms.y].x -= jmass * a12 * xrij;
      coords[atoms.y].y -= jmass * a12 * yrij;
      coords[atoms.y].z -= jmass * a12 * zrij;

      coords[atoms.z].x -= kmass * a13 * xrik;
      coords[atoms.z].y -= kmass * a13 * yrik;
      coords[atoms.z].z -= kmass * a13 * zrik;

      coords[atoms.w].x -= lmass * a14 * xril;
      coords[atoms.w].y -= lmass * a14 * yril;
      coords[atoms.w].z -= lmass * a14 * zril;
    }
  }

  return;
}

void CudaHolonomicConstraint::constrainShakeAtoms(const double4 *coordsRef) {
  if (m_ShakeAtoms.size() > 0) {
    double4 *coords =
        m_Context->getCoordinatesChargesDP().getDeviceArray().data();

    constexpr int numThreads = 128;
    const int numBlocks =
        (static_cast<int>(m_ShakeAtoms.size()) + numThreads - 1) / numThreads;

    Shake2Kernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
        coords, coordsRef, m_ShakeAtoms.getDeviceArray().data(),
        m_ShakeParams.getDeviceArray().data(),
        static_cast<int>(m_ShakeAtoms.size()));

    Shake3Kernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
        coords, coordsRef, m_ShakeAtoms.getDeviceArray().data(),
        m_ShakeParams.getDeviceArray().data(),
        static_cast<int>(m_ShakeAtoms.size()));

    Shake4Kernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
        coords, coordsRef, m_ShakeAtoms.getDeviceArray().data(),
        m_ShakeParams.getDeviceArray().data(),
        static_cast<int>(m_ShakeAtoms.size()));
  }

  return;
}

__global__ static void
UpdateVelocitiesKernel(double4 *__restrict__ velMass,
                       const double4 *__restrict__ coords,
                       const double4 *__restrict__ coordsStored,
                       const int numAtoms, const double invTimeStep) {

  const int index = blockDim.x * blockIdx.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    const double x = coords[i].x;
    const double y = coords[i].y;
    const double z = coords[i].z;

    const double x0 = coordsStored[i].x;
    const double y0 = coordsStored[i].y;
    const double z0 = coordsStored[i].z;

    velMass[i].x += invTimeStep * (x - x0);
    velMass[i].y += invTimeStep * (y - y0);
    velMass[i].z += invTimeStep * (z - z0);
  }

  return;
}

void CudaHolonomicConstraint::updateVelocities(void) {
  constexpr int numThreads = 128;
  const int numBlocks =
      (m_Context->getNumAtoms() + numThreads - 1) / numThreads;

  UpdateVelocitiesKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_Context->getVelocitiesInverseMasses().getDeviceArray().data(),
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_CoordsStored.getDeviceArray().data(), m_Context->getNumAtoms(),
      1.0 / m_TimeStep);

  return;
}
