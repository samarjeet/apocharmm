// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CudaABNRMinimizer.h"

#include "ApoCharmmError.h"
#include "EnergyTable.h"
#include "cuda_utils.h"
#include "gpu_utils.h"
#include "str_utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <string>
#include <utility>
#include <vector>

namespace {

// Some choices in this file exist only to follow CHARMM's arithmetic: the
// operation order of the eigensolver and of the sums in the residual and step
// kernels, the rounded machine epsilon, and the single-precision step-size
// factors.

// The method's own parameters, which apoCHARMM does not expose: at most MINDIM
// earlier points span the subspace; eigenvalues up to EIGRNG times the largest
// one are left out; a combined step longer than STPLIM angstroms is scaled
// down; a trial point up to STRICT kcal/mol above the current point is
// accepted; more than TOLITR evaluations without an accepted point end the
// minimization; FMEM, the memory of the step and gradient averages, is zero;
// and PSTRCT, a tolerance on the largest relative change of a coordinate, is
// zero, so it never ends a minimization and is only printed.
constexpr int MINDIM = 5;
constexpr double EIGRNG = 0.0005;
constexpr double PSTRCT = 0.0;
constexpr double STPLIM = 1.0;
constexpr double STRICT = 0.1;
constexpr int TOLITR = 100;
constexpr double FMEM = 0.0;

// RSMALL is the smallest divisor magnitude (see SafeDivisor); RPRECI is the
// machine epsilon rounded to six digits, which the QL iterations test against.
constexpr double RSMALL = 1.0e-10;
constexpr double RPRECI = 2.22045e-16;

// Threads per block and atoms per thread of the reductions. The subspace
// reduction sums MINDIM + MINDIM * MINDIM values at once.
constexpr int REDUCTION_BLOCK_SIZE = 256;
constexpr int REDUCTION_ATOMS_PER_THREAD = 4;
constexpr int NUM_SUBSPACE_SUMS = MINDIM + MINDIM * MINDIM;

/**
 * @brief Returns `x` with its magnitude raised to at least `RSMALL`, keeping
 * its sign, for use as a divisor.
 */
double SafeDivisor(const double x) {
  return std::copysign(std::max(std::abs(x), RSMALL), x);
}

/**
 * @brief Formats a value as a Fortran `Gw.d` field.
 *
 * Fortran 2008 (10.7.5.2.2) writes zero as `F(w-4).(d-1)` followed by four
 * blanks, a magnitude in [0.1, 10^d) as `F(w-4).d'` with as many decimals as
 * the magnitude leaves followed by four blanks, and anything else as `Ew.d`,
 * all with round-to-nearest bounds.
 */
std::string FormatFortranG(const double value, const std::size_t width,
                           const int decimals) {
  const double magnitude = std::abs(value);
  if (magnitude == 0.0)
    return apo::format_fortran_fixed(value, width - 4, decimals - 1) + "    ";

  if (magnitude >= 0.1 - 0.5 * std::pow(10.0, -decimals - 1)) {
    double limit = 1.0 - 0.5 * std::pow(10.0, -decimals);
    for (int fixedDecimals = decimals; fixedDecimals >= 0; fixedDecimals--) {
      if (magnitude < limit)
        return apo::format_fortran_fixed(value, width - 4, fixedDecimals) +
               "    ";
      limit *= 10.0;
    }
  }

  std::string field = apo::format_fortran_double(value, width, decimals);
  std::replace(field.begin(), field.end(), 'D', 'E');
  return field;
}

/**
 * @brief Computes the eigenvalues and eigenvectors of a symmetric matrix.
 *
 * The matrix is reduced to tridiagonal form by Householder reflections and
 * diagonalized by implicit QL iterations, and the eigenvectors are
 * transformed back. The loops follow CHARMM's `EIGRS` operation for
 * operation, so the same matrix gives the same eigensystem, where a library
 * solver would differ in the last digits.
 *
 * @param[out] values The `n` eigenvalues in ascending order.
 * @param[out] vectors The eigenvectors in column-major order. Column `i`
 * belongs to eigenvalue `i`.
 * @param[in] matrix Symmetric `n` x `n` matrix in column-major order.
 * @param[in] n Order of the matrix.
 * @return Zero, or `128 + l` when the QL iterations for eigenvalue `l`,
 * counted from one, do not converge in 30 iterations.
 */
int SymmetricEigensystem(std::vector<double> &values,
                         std::vector<double> &vectors,
                         const std::vector<double> &matrix, const int n) {
  // The arrays index from one, so the loops keep their one-based bounds. a
  // holds the upper triangle packed by columns.
  std::vector<double> a(n * (n + 1) / 2 + 1, 0.0);
  std::vector<double> d(n + 1, 0.0);
  std::vector<double> e(n + 1, 0.0);
  std::vector<double> z((n + 1) * (n + 1), 0.0);
  const auto Z = [&z, n](const int row, const int col) -> double & {
    return z[row + col * (n + 1)];
  };

  int k = 1;
  for (int j = 1; j <= n; j++) {
    for (int i = 1; i <= j; i++)
      a[k++] = matrix[(i - 1) + (j - 1) * n];
  }

  // Householder reduction to symmetric tridiagonal form.
  int nn = (n * (n + 1)) / 2 - 1;
  int nbeg = nn + 1 - n;
  for (int ii = 1; ii <= n; ii++) {
    const int i = n + 1 - ii;
    const int l = i - 1;
    double h = 0.0;
    double scale = 0.0;

    for (int kk = 1, nk = nn; kk <= l; kk++, nk--)
      scale += std::abs(a[nk]);

    if (scale == 0.0)
      e[i] = 0.0;
    else {
      for (int kk = 1, nk = nn; kk <= l; kk++, nk--) {
        a[nk] /= scale;
        h += a[nk] * a[nk];
      }

      double f = a[nn];
      double g = -std::copysign(std::sqrt(h), f);
      e[i] = scale * g;
      h -= f * g;
      a[nn] = f - g;

      if (l != 1) {
        f = 0.0;
        int jk1 = 1;
        for (int j = 1; j <= l; j++) {
          g = 0.0;
          int ik = nbeg + 1;
          int jk = jk1;
          for (int kk = 1; kk <= j; kk++) {
            g += a[jk] * a[ik];
            jk++;
            ik++;
          }
          if (l >= j + 1) {
            jk += j - 1;
            for (int kk = j + 1; kk <= l; kk++) {
              g += a[jk] * a[ik];
              jk += kk;
              ik++;
            }
          }
          e[j] = g / h;
          f += e[j] * a[nbeg + j];
          jk1 += j;
        }

        const double hh = f / (h + h);
        int jk = 1;
        for (int j = 1; j <= l; j++) {
          f = a[nbeg + j];
          g = e[j] - hh * f;
          e[j] = g;
          for (int kk = 1; kk <= j; kk++) {
            a[jk] = a[jk] - f * e[kk] - g * a[nbeg + kk];
            jk++;
          }
        }
      }

      for (int kk = 1; kk <= l; kk++)
        a[nbeg + kk] = scale * a[nbeg + kk];
    }

    d[i] = a[nbeg + i];
    a[nbeg + i] = h * scale * scale;
    nbeg = nbeg - i + 1;
    nn = nn - i;
  }

  for (int i = 1; i <= n; i++)
    Z(i, i) = 1.0;

  // Implicit QL iterations on the tridiagonal matrix.
  if (n > 1) {
    for (int i = 2; i <= n; i++)
      e[i - 1] = e[i];
    e[n] = 0.0;

    double b = 0.0;
    double f = 0.0;
    for (int l = 1; l <= n; l++) {
      int iterations = 0;
      double h = RPRECI * (std::abs(d[l]) + std::abs(e[l]));
      if (b < h)
        b = h;

      // Look for a small subdiagonal element.
      int m = l;
      while (m < n && std::abs(e[m]) > b)
        m++;

      if (m != l) {
        do {
          if (iterations == 30)
            return 128 + l;
          iterations++;

          const int l1 = l + 1;
          double g = d[l];
          double p = (d[l1] - g) / (e[l] + e[l]);
          double r = std::abs(p);
          if (RPRECI * std::abs(p) < 1.0)
            r = std::sqrt(p * p + 1.0);
          d[l] = e[l] / (p + std::copysign(r, p));
          h = g - d[l];
          for (int i = l1; i <= n; i++)
            d[i] -= h;
          f += h;

          // QL transformation.
          p = d[m];
          double c = 1.0;
          double s = 0.0;
          for (int i = m - 1; i >= l; i--) {
            g = c * e[i];
            h = c * p;
            if (std::abs(p) >= std::abs(e[i])) {
              c = e[i] / p;
              r = std::sqrt(c * c + 1.0);
              e[i + 1] = s * p * r;
              s = c / r;
              c = 1.0 / r;
            } else {
              c = p / e[i];
              r = std::sqrt(c * c + 1.0);
              e[i + 1] = s * e[i] * r;
              s = 1.0 / r;
              c = c * s;
            }
            p = c * d[i] - s * g;
            d[i + 1] = h + s * (c * g + s * d[i]);

            // Form the eigenvectors.
            for (int kk = 1; kk <= n; kk++) {
              const double zh = Z(kk, i + 1);
              Z(kk, i + 1) = s * Z(kk, i) + c * zh;
              Z(kk, i) = c * Z(kk, i) - s * zh;
            }
          }
          e[l] = s * p;
          d[l] = c * p;
        } while (std::abs(e[l]) > b);
      }

      d[l] = d[l] + f;
    }

    // Order the eigenvalues and eigenvectors.
    for (int i = 1; i <= n; i++) {
      int kmin = i;
      double p = d[i];
      for (int j = i + 1; j <= n; j++) {
        if (d[j] < p) {
          kmin = j;
          p = d[j];
        }
      }
      if (kmin != i) {
        d[kmin] = d[i];
        d[i] = p;
        for (int j = 1; j <= n; j++)
          std::swap(Z(j, i), Z(j, kmin));
      }
    }
  }

  // Transform the eigenvectors back.
  for (int i = 2; i <= n; i++) {
    const int l = i - 1;
    const int ia = (i * l) / 2;
    const double h = a[ia + i];
    if (h == 0.0)
      continue;
    for (int j = 1; j <= n; j++) {
      double s = 0.0;
      for (int kk = 1; kk <= l; kk++)
        s += a[ia + kk] * Z(kk, j);
      s /= h;
      for (int kk = 1; kk <= l; kk++)
        Z(kk, j) -= s * a[ia + kk];
    }
  }

  values.assign(n, 0.0);
  vectors.assign(n * n, 0.0);
  for (int col = 1; col <= n; col++) {
    values[col - 1] = d[col];
    for (int row = 1; row <= n; row++)
      vectors[(row - 1) + (col - 1) * n] = Z(row, col);
  }

  return 0;
}

} // namespace

CudaABNRMinimizer::CudaABNRMinimizer(void)
    : CudaMinimizer(), m_Coordinates(), m_Gradients(),
      m_CoordinateDifferences(), m_GradientDifferences(), m_Residual(),
      m_Step(), m_Move(MINDIM), m_PartialSums(), m_Sums(NUM_SUBSPACE_SUMS) {}

//
// out = a - b.
//
__global__ static void DifferenceKernel(double4 *__restrict__ out,
                                        const double4 *__restrict__ a,
                                        const double4 *__restrict__ b,
                                        const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    out[i] =
        make_double4(a[i].x - b[i].x, a[i].y - b[i].y, a[i].z - b[i].z, 0.0);
  }

  return;
}

//
// Each block sums, in a fixed order over a contiguous range of atoms, the
// products of the reduced derivative and second-derivative matrix: sum i is
// coordinateDifferences[i] . bestGradient, and sum MINDIM + i * MINDIM + j is
// gradientDifferences[i] . coordinateDifferences[j], for i and j below dimSub.
//
template <int blockSize, int atomsPerThread>
__global__ static void
SubspacePartialSumsKernel(double *__restrict__ partialSums,
                          const double4 *__restrict__ bestGradient,
                          const double4 *__restrict__ coordinateDifferences,
                          const double4 *__restrict__ gradientDifferences,
                          const int dimSub, const int numAtoms) {
  constexpr int ATOMS_PER_BLOCK = blockSize * atomsPerThread;

  const int blockStart = blockIdx.x * ATOMS_PER_BLOCK;

  double sums[NUM_SUBSPACE_SUMS];

#pragma unroll
  for (int v = 0; v < NUM_SUBSPACE_SUMS; v++)
    sums[v] = 0.0;

  for (int item = 0; item < atomsPerThread; item++) {
    const int idx = item * blockSize + threadIdx.x + blockStart;

    if (idx < numAtoms) {
      const double4 g = bestGradient[idx];

#pragma unroll
      for (int i = 0; i < MINDIM; i++) {
        if (i < dimSub) {
          const double4 dp = coordinateDifferences[i * numAtoms + idx];
          sums[i] += dp.x * g.x + dp.y * g.y + dp.z * g.z;

          const double4 dg = gradientDifferences[i * numAtoms + idx];

#pragma unroll
          for (int j = 0; j < MINDIM; j++) {
            if (j < dimSub) {
              const double4 dq = coordinateDifferences[j * numAtoms + idx];
              sums[MINDIM + i * MINDIM + j] +=
                  dg.x * dq.x + dg.y * dq.y + dg.z * dq.z;
            }
          }
        }
      }
    }
  }

  __shared__ BlockReduceSumStorage<double, blockSize, NUM_SUBSPACE_SUMS> cache;

  BlockReduceSum<double, blockSize, NUM_SUBSPACE_SUMS>(sums, cache);

  if (threadIdx.x == 0) {
#pragma unroll
    for (int v = 0; v < NUM_SUBSPACE_SUMS; v++)
      partialSums[blockIdx.x * NUM_SUBSPACE_SUMS + v] = sums[v];
  }

  return;
}

//
// One block adds the partial sums of each value in a fixed order.
//
template <int blockSize, int numValues>
__global__ static void
FinalizeSumsKernel(double *__restrict__ sums,
                   const double *__restrict__ partialSums,
                   const int numPartialSums) {
  double values[numValues];

#pragma unroll
  for (int v = 0; v < numValues; v++)
    values[v] = 0.0;

  for (int i = threadIdx.x; i < numPartialSums; i += blockSize) {
#pragma unroll
    for (int v = 0; v < numValues; v++)
      values[v] += partialSums[i * numValues + v];
  }

  __shared__ BlockReduceSumStorage<double, blockSize, numValues> cache;

  BlockReduceSum<double, blockSize, numValues>(values, cache);

  if (threadIdx.x == 0) {
#pragma unroll
    for (int v = 0; v < numValues; v++)
      sums[v] = values[v];
  }

  return;
}

//
// residual = bestGradient - sum_j move[j] * gradientDifferences[j], with the
// terms subtracted one at a time in order of j.
//
__global__ static void
ResidualKernel(double4 *__restrict__ residual,
               const double4 *__restrict__ bestGradient,
               const double *__restrict__ move,
               const double4 *__restrict__ gradientDifferences,
               const int dimSub, const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    double4 r = bestGradient[i];
    for (int j = 0; j < dimSub; j++) {
      const double4 dg = gradientDifferences[j * numAtoms + i];
      r.x = r.x - move[j] * dg.x;
      r.y = r.y - move[j] * dg.y;
      r.z = r.z - move[j] * dg.z;
    }
    residual[i] = make_double4(r.x, r.y, r.z, 0.0);
  }

  return;
}

//
// step = scale * residual + sum_j move[j] * coordinateDifferences[j], with the
// terms added one at a time in order of j. With dimSub zero, this scales a
// vector; step may then be the same array as residual.
//
__global__ static void
StepKernel(double4 *step, const double4 *residual,
           const double *__restrict__ move,
           const double4 *__restrict__ coordinateDifferences, const int dimSub,
           const int numAtoms, const double scale) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    const double4 r = residual[i];
    double x = scale * r.x;
    double y = scale * r.y;
    double z = scale * r.z;
    for (int j = 0; j < dimSub; j++) {
      const double4 dp = coordinateDifferences[j * numAtoms + i];
      x = x + move[j] * dp.x;
      y = y + move[j] * dp.y;
      z = z + move[j] * dp.z;
    }
    step[i] = make_double4(x, y, z, 0.0);
  }

  return;
}

//
// trial = best - step, keeping the charges.
//
__global__ static void TrialPointKernel(double4 *__restrict__ trial,
                                        const double4 *__restrict__ best,
                                        const double4 *__restrict__ step,
                                        const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    trial[i] = make_double4(best[i].x - step[i].x, best[i].y - step[i].y,
                            best[i].z - step[i].z, best[i].w);
  }

  return;
}

MinimizationExitReason
CudaABNRMinimizer::minimizeImpl(std::ostream &output, const int numSteps,
                                const int printFrequency) {
  const int numAtoms = m_Context->getNumAtoms();
  const std::size_t numRecords = static_cast<std::size_t>(numAtoms);

  // Room for MINDIM + 2 points and MINDIM differences of each kind.
  if (m_Coordinates.size() != (MINDIM + 2) * numRecords) {
    m_Coordinates.resize((MINDIM + 2) * numRecords);
    m_Gradients.resize((MINDIM + 2) * numRecords);
    m_CoordinateDifferences.resize(MINDIM * numRecords);
    m_GradientDifferences.resize(MINDIM * numRecords);
    m_Residual.resize(numRecords);
    m_Step.resize(numRecords);
  }

  double4 *coords =
      m_Context->getCoordinatesChargesDP().getDeviceArray().data();

  constexpr int numThreads = 128;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  double sdstp = this->getStepSize();
  const double tolfun = this->getEnergyTolerance();
  const double tolgrd = this->getGradientTolerance();
  const double tolstp = this->getStepTolerance();

  // The request and the settings come first when the print frequency is not
  // zero.
  if (printFrequency != 0) {
    output << "\n\n ABNER> An energy minimization has been requested.\n\n"
           << " EIGRNG = " << apo::format_fortran_fixed(EIGRNG, 12, 7)
           << "   MINDIM = " << std::setw(12) << MINDIM << '\n'
           << " NPRINT = " << std::setw(12) << printFrequency
           << "   NSTEP  = " << std::setw(12) << numSteps << '\n'
           << " PSTRCT = " << apo::format_fortran_fixed(PSTRCT, 12, 7)
           << "   SDSTP  = " << apo::format_fortran_fixed(sdstp, 12, 7) << '\n'
           << " STPLIM = " << apo::format_fortran_fixed(STPLIM, 12, 7)
           << "   STRICT = " << apo::format_fortran_fixed(STRICT, 12, 7) << '\n'
           << " TOLFUN = " << apo::format_fortran_fixed(tolfun, 12, 7)
           << "   TOLGRD = " << apo::format_fortran_fixed(tolgrd, 12, 7) << '\n'
           << " TOLITR = " << std::setw(12) << TOLITR
           << "   TOLSTP = " << apo::format_fortran_fixed(tolstp, 12, 7) << '\n'
           << " FMEM   = " << apo::format_fortran_fixed(FMEM, 12, 7) << '\n';
  }

  // The stored points: best is the current point, trial receives the next
  // one, and prev lists the earlier points. The energies start at zero.
  const int mindim = std::min(MINDIM, m_NumVariables);
  std::vector<double> func(mindim + 2, 0.0);
  std::vector<double> gnrm(mindim + 2, 0.0);
  std::vector<int> prev(mindim);
  for (int i = 0; i < mindim; i++)
    prev[i] = i;
  int best = mindim;
  int trial = mindim + 1;

  int dimSub = 0;
  int nrplc = 0;
  int ntries = 0;
  int neval = 1;
  int neval0 = neval;
  int ncalls = 0;
  bool reset = true;
  bool newStep = false;
  bool sdFlag = true;
  double stplen = 0.0;
  const double sqrtnp = std::sqrt(static_cast<double>(m_NumVariables));
  constexpr double STPMIN = 0.0;

  copy_DtoD_async<double4>(
      coords, m_Coordinates.getDeviceArray().data() + best * numAtoms,
      numRecords, *m_Stream);

  // The factors 10, 0.99, 1.2, 1.6, 1.5, 0.9, and 0.8 are single-precision
  // literals (see the note at the top of the file).
  if (sdstp < 10.0f * tolstp) {
    output << " ABNER2> The SD step is being increased to 10.0 * TOLSTP. The "
              "old SD step = "
           << FormatFortranG(sdstp, 11, 4)
           << " and TOLSTP = " << FormatFortranG(tolstp, 11, 4) << '\n';
    sdstp = 10.0f * tolstp;
  }

  // The starting point is its own constraint reference.
  this->evaluate(m_Coordinates.getDeviceArray().data() + best * numAtoms);
  this->storeEvaluation(best);
  func[best] = m_Energy;

  if (printFrequency != 0)
    this->writeEnergyTable(output, apo::EnergyTableType::MINI, true, 0, 0.0);

  double gradav = m_GradientRms;
  gnrm[best] = gradav;
  double stepav = gradav;

  MinimizationExitReason reason = MinimizationExitReason::STEP_LIMIT;
  bool converged = false;

  for (;;) {
    if (reset) {
      dimSub = 0;
      nrplc = 0;
      reset = false;
      sdFlag = true;
    } else {
      // Rearrange the stored points.
      if (newStep) {
        if (dimSub < mindim)
          dimSub++;
        const int temp = prev[dimSub - 1];
        for (int i = dimSub - 1; i >= 1; i--)
          prev[i] = prev[i - 1];
        prev[0] = best;
        best = trial;
        trial = temp;
        nrplc = 0;
        sdFlag = false;
      } else {
        // Positions in prev count from one here; mindim + 1 means none.
        int irplc = mindim + 1;
        for (int i = dimSub; i >= 1; i--) {
          if (func[trial] < func[prev[i - 1]])
            irplc = i;
        }

        if (dimSub < mindim) {
          if (irplc > mindim)
            irplc = dimSub + 1;
          dimSub++;
          nrplc = 0;
          sdFlag = false;
        }

        nrplc++;
        if (nrplc > 1)
          sdFlag = true;

        if (irplc <= mindim) {
          const int temp = prev[dimSub - 1];
          for (int i = dimSub - 1; i >= irplc; i--)
            prev[i] = prev[i - 1];
          prev[irplc - 1] = trial;
          trial = temp;
        } else {
          if (!sdFlag)
            dimSub = dimSub / 2;
          sdFlag = true;
        }
      }

      // The Newton-Raphson step: the reduced derivative and second-derivative
      // matrix, its eigensystem, and the move in the subspace.
      if (!sdFlag) {
        for (int i = 0; i < dimSub; i++) {
          const int previous = prev[i];

          cudaCheckLaunch(
              DifferenceKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
                  m_CoordinateDifferences.getDeviceArray().data() +
                      i * numAtoms,
                  m_Coordinates.getDeviceArray().data() + previous * numAtoms,
                  m_Coordinates.getDeviceArray().data() + best * numAtoms,
                  numAtoms));

          cudaCheckLaunch(
              DifferenceKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
                  m_GradientDifferences.getDeviceArray().data() + i * numAtoms,
                  m_Gradients.getDeviceArray().data() + previous * numAtoms,
                  m_Gradients.getDeviceArray().data() + best * numAtoms,
                  numAtoms));
        }

        constexpr int ATOMS_PER_BLOCK =
            REDUCTION_BLOCK_SIZE * REDUCTION_ATOMS_PER_THREAD;
        const int numReductionBlocks =
            (numAtoms + ATOMS_PER_BLOCK - 1) / ATOMS_PER_BLOCK;
        const std::size_t numPartialSums =
            static_cast<std::size_t>(numReductionBlocks) * NUM_SUBSPACE_SUMS;
        if (m_PartialSums.size() < numPartialSums)
          m_PartialSums.resize(numPartialSums);

        cudaCheckLaunch(
            SubspacePartialSumsKernel<REDUCTION_BLOCK_SIZE,
                                      REDUCTION_ATOMS_PER_THREAD>
            <<<numReductionBlocks, REDUCTION_BLOCK_SIZE, 0, *m_Stream>>>(
                m_PartialSums.getDeviceArray().data(),
                m_Gradients.getDeviceArray().data() + best * numAtoms,
                m_CoordinateDifferences.getDeviceArray().data(),
                m_GradientDifferences.getDeviceArray().data(), dimSub,
                numAtoms));

        cudaCheckLaunch(
            FinalizeSumsKernel<REDUCTION_BLOCK_SIZE, NUM_SUBSPACE_SUMS>
            <<<1, REDUCTION_BLOCK_SIZE, 0, *m_Stream>>>(
                m_Sums.getDeviceArray().data(),
                m_PartialSums.getDeviceArray().data(), numReductionBlocks));

        m_Sums.transferToHost(*m_Stream);

        std::vector<double> vred(dimSub);
        std::vector<double> secder(dimSub * dimSub);
        for (int i = 0; i < dimSub; i++) {
          vred[i] = m_Sums[i];
          secder[i + i * dimSub] = m_Sums[MINDIM + i * MINDIM + i];
        }
        for (int i = 0; i < dimSub; i++) {
          for (int j = i + 1; j < dimSub; j++) {
            const double temp = 0.5 * (m_Sums[MINDIM + i * MINDIM + j] +
                                       m_Sums[MINDIM + j * MINDIM + i]);
            secder[i + j * dimSub] = temp;
            secder[j + i * dimSub] = temp;
          }
        }

        std::vector<double> eval;
        std::vector<double> evec;
        const int ier = SymmetricEigensystem(eval, evec, secder, dimSub);
        if (ier != 0) {
          // A failed diagonalization ends the minimization with a runtime
          // error.
          output << "\n ABNER2> Possible error in diagonalization. IER = "
                 << std::setw(5) << ier << "\n\n";
          output.flush();
          APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                          "ABNR could not diagonalize its second-derivative "
                          "matrix; EIGRS returned IER = " +
                              std::to_string(ier));
        }

        std::vector<double> &xred = m_Move.getHostArray();
        std::fill(xred.begin(), xred.end(), 0.0);

        const double eigmax = eval[dimSub - 1];
        if (eigmax <= 0.0)
          sdFlag = true;
        else {
          for (int i = 0; i < dimSub; i++) {
            const double eigval = eval[i];
            if (eigval / SafeDivisor(eigmax) > EIGRNG) {
              double temp = 0.0;
              for (int j = 0; j < dimSub; j++)
                temp += vred[j] * evec[j + i * dimSub];
              for (int j = 0; j < dimSub; j++)
                xred[j] += evec[j + i * dimSub] * temp / SafeDivisor(eigval);
            }
          }

          m_Move.transferToDevice(*m_Stream);

          // The residual gradient and the step along it and in the subspace.
          cudaCheckLaunch(
              ResidualKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
                  m_Residual.getDeviceArray().data(),
                  m_Gradients.getDeviceArray().data() + best * numAtoms,
                  m_Move.getDeviceArray().data(),
                  m_GradientDifferences.getDeviceArray().data(), dimSub,
                  numAtoms));

          const double rsdlen = std::sqrt(
              this->sumOfProducts(m_Residual.getDeviceArray().data(),
                                  m_Residual.getDeviceArray().data()));
          const double rsdscl = sdstp / SafeDivisor(rsdlen);

          cudaCheckLaunch(StepKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
              m_Step.getDeviceArray().data(),
              m_Residual.getDeviceArray().data(),
              m_Move.getDeviceArray().data(),
              m_CoordinateDifferences.getDeviceArray().data(), dimSub, numAtoms,
              rsdscl));
        }
      }
    }

    // Choose the step: steepest descent when required, then the checks of its
    // length.
    bool underflow = false;
    for (;;) {
      if (sdFlag) {
        copy_DtoD_async<double4>(
            m_Gradients.getDeviceArray().data() + best * numAtoms,
            m_Residual.getDeviceArray().data(), numRecords, *m_Stream);

        const double sdscl = sdstp / SafeDivisor(sqrtnp * gnrm[best]);

        cudaCheckLaunch(StepKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_Step.getDeviceArray().data(), m_Residual.getDeviceArray().data(),
            m_Move.getDeviceArray().data(),
            m_CoordinateDifferences.getDeviceArray().data(), 0, numAtoms,
            sdscl));
      }

      cudaCheckLaunch(TrialPointKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
          m_Coordinates.getDeviceArray().data() + trial * numAtoms,
          m_Coordinates.getDeviceArray().data() + best * numAtoms,
          m_Step.getDeviceArray().data(), numAtoms));

      stplen = std::sqrt(this->sumOfProducts(m_Step.getDeviceArray().data(),
                                             m_Step.getDeviceArray().data()));

      if (stplen > STPLIM && !sdFlag) {
        const double cgscl = 0.99f * STPLIM / SafeDivisor(stplen);

        cudaCheckLaunch(StepKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
            m_Step.getDeviceArray().data(), m_Step.getDeviceArray().data(),
            m_Move.getDeviceArray().data(),
            m_CoordinateDifferences.getDeviceArray().data(), 0, numAtoms,
            cgscl));
        continue;
      }

      if (stplen <= 0.0) {
        if (sdFlag) {
          underflow = true;
          break;
        }
        sdFlag = true;
        continue;
      }

      break;
    }

    if (underflow) {
      reason = MinimizationExitReason::STEP_SIZE_UNDERFLOW;
      converged = true;
      break;
    }

    // Evaluate the trial point, with the current point as the constraint
    // reference.
    ncalls++;

    copy_DtoD_async<double4>(m_Coordinates.getDeviceArray().data() +
                                 trial * numAtoms,
                             coords, numRecords, *m_Stream);
    this->evaluate(m_Coordinates.getDeviceArray().data() + best * numAtoms);
    this->storeEvaluation(trial);
    func[trial] = m_Energy;

    if (printFrequency != 0 && ncalls % printFrequency == 0) {
      this->writeEnergyTable(output, apo::EnergyTableType::MINI, false, ncalls,
                             sdstp);
    }

    const double fdiff = func[trial] - func[best];
    gnrm[trial] = m_GradientRms;

    neval++;
    if (neval - neval0 > TOLITR) {
      reason = MinimizationExitReason::ITERATION_LIMIT;
      converged = true;
    }

    gradav = FMEM * gradav + (1.0 - FMEM) * gnrm[trial];
    stepav = FMEM * stepav + (1.0 - FMEM) * stplen;

    newStep = (fdiff <= STRICT);
    if (newStep)
      neval0 = neval;

    // Readjust the step size.
    const double rsdslp = this->sumOfProducts(
        m_Residual.getDeviceArray().data(),
        m_Gradients.getDeviceArray().data() + trial * numAtoms);
    if (sdFlag) {
      if (newStep) {
        // 1.6 to the power ntries in single precision, by repeated squaring as
        // gfortran computes a real to an integer power.
        float growth = (ntries % 2 != 0) ? 1.6f : 1.0f;
        float factor = 1.6f;
        for (int n = ntries / 2; n > 0; n /= 2) {
          factor *= factor;
          if (n % 2 != 0)
            growth *= factor;
        }

        sdstp = sdstp * 1.2f * growth;
        ntries = 0;
      } else {
        ntries++;
        sdstp = sdstp * 0.5;
      }
    } else {
      if (newStep) {
        if (rsdslp > 0.0)
          sdstp = sdstp * 1.5f;
        else
          sdstp = sdstp * 0.9f;
      } else {
        if (sdstp > 0.5 * stplen)
          sdstp = sdstp * 0.8f;
      }
    }
    if (sdstp < STPMIN)
      sdstp = STPMIN;

    // A later test overrides an earlier one.
    if (std::abs(func[trial] - func[best]) <= tolfun) {
      reason = MinimizationExitReason::ENERGY_TOLERANCE;
      converged = true;
    }

    if (stepav <= tolstp) {
      reason = MinimizationExitReason::STEP_TOLERANCE;
      converged = true;
    }

    if (gradav <= tolgrd) {
      reason = MinimizationExitReason::GRADIENT_TOLERANCE;
      converged = true;
    }

    if (converged || ncalls >= numSteps)
      break;
  }

  // The context ends at the current point, or at the last trial point when
  // its energy is lower.
  if (func[trial] < func[best])
    best = trial;

  copy_DtoD_async<double4>(m_Coordinates.getDeviceArray().data() +
                               best * numAtoms,
                           coords, numRecords, *m_Stream);
  cudaCheck(cudaStreamSynchronize(*m_Stream));

  if (printFrequency != 0) {
    output << "\n ABNER> Minimization exiting with ";

    if (reason == MinimizationExitReason::GRADIENT_TOLERANCE) {
      output << "gradient tolerance ("
             << apo::format_fortran_fixed(tolgrd, 10, 7) << ") satisfied.";
    } else if (reason == MinimizationExitReason::STEP_TOLERANCE) {
      output << "step tolerance (" << apo::format_fortran_fixed(tolstp, 10, 7)
             << ") satisfied.";
    } else if (reason == MinimizationExitReason::ENERGY_TOLERANCE) {
      output << "function tolerance ("
             << apo::format_fortran_fixed(tolfun, 10, 7) << ") satisfied.";
    } else if (reason == MinimizationExitReason::ITERATION_LIMIT) {
      output << "iteration limit (" << std::setw(5) << TOLITR << ") exceeded.";
    } else if (reason == MinimizationExitReason::STEP_SIZE_UNDERFLOW) {
      output << "step-size underflow. Last step was "
             << FormatFortranG(sdstp, 12, 4);
    } else {
      // An I5 field overflows to asterisks.
      const std::string field = std::to_string(numSteps);
      output << "number of steps limit ("
             << ((field.size() > 5)
                     ? std::string(5, '*')
                     : std::string(5 - field.size(), ' ') + field)
             << ") exceeded.";
    }

    output << "\n\n";
  }

  this->writeEnergyTable(output, apo::EnergyTableType::ABNR, true, ncalls,
                         sdstp);

  return reason;
}

//
// Each block sums, in a fixed order, a . b over a contiguous range of atoms.
//
template <int blockSize, int atomsPerThread>
__global__ static void
DotProductPartialSumsKernel(double *__restrict__ partialSums,
                            const double4 *__restrict__ a,
                            const double4 *__restrict__ b, const int numAtoms) {
  constexpr int ATOMS_PER_BLOCK = blockSize * atomsPerThread;

  const int blockStart = blockIdx.x * ATOMS_PER_BLOCK;

  double sum[1] = {0.0};

#pragma unroll
  for (int item = 0; item < atomsPerThread; item++) {
    const int idx = item * blockSize + threadIdx.x + blockStart;

    if (idx < numAtoms)
      sum[0] += a[idx].x * b[idx].x + a[idx].y * b[idx].y + a[idx].z * b[idx].z;
  }

  __shared__ BlockReduceSumStorage<double, blockSize, 1> cache;

  BlockReduceSum<double, blockSize, 1>(sum, cache);

  if (threadIdx.x == 0)
    partialSums[blockIdx.x] = sum[0];

  return;
}

double CudaABNRMinimizer::sumOfProducts(const double4 *a, const double4 *b) {
  const int numAtoms = m_Context->getNumAtoms();

  constexpr int ATOMS_PER_BLOCK =
      REDUCTION_BLOCK_SIZE * REDUCTION_ATOMS_PER_THREAD;
  const int numBlocks = (numAtoms + ATOMS_PER_BLOCK - 1) / ATOMS_PER_BLOCK;

  if (m_PartialSums.size() < static_cast<std::size_t>(numBlocks))
    m_PartialSums.resize(static_cast<std::size_t>(numBlocks));

  cudaCheckLaunch(DotProductPartialSumsKernel<REDUCTION_BLOCK_SIZE,
                                              REDUCTION_ATOMS_PER_THREAD>
                  <<<numBlocks, REDUCTION_BLOCK_SIZE, 0, *m_Stream>>>(
                      m_PartialSums.getDeviceArray().data(), a, b, numAtoms));

  cudaCheckLaunch(FinalizeSumsKernel<REDUCTION_BLOCK_SIZE, 1>
                  <<<1, REDUCTION_BLOCK_SIZE, 0, *m_Stream>>>(
                      m_Sums.getDeviceArray().data(),
                      m_PartialSums.getDeviceArray().data(), numBlocks));

  m_Sums.transferToHost(*m_Stream);

  return m_Sums[0];
}

//
// Copies the projected gradient out of the force array of the context.
//
__global__ static void CopyGradientKernel(double4 *__restrict__ gradient,
                                          const double *__restrict__ forces,
                                          const int forceStride,
                                          const int numAtoms) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  for (int i = index; i < numAtoms; i += stride) {
    gradient[i] =
        make_double4(forces[0 * forceStride + i], forces[1 * forceStride + i],
                     forces[2 * forceStride + i], 0.0);
  }

  return;
}

void CudaABNRMinimizer::storeEvaluation(const int slot) {
  const int numAtoms = m_Context->getNumAtoms();

  copy_DtoD_async<double4>(
      m_Context->getCoordinatesChargesDP().getDeviceArray().data(),
      m_Coordinates.getDeviceArray().data() + slot * numAtoms,
      static_cast<std::size_t>(numAtoms), *m_Stream);

  constexpr int numThreads = 128;
  const int numBlocks = (numAtoms + numThreads - 1) / numThreads;

  cudaCheckLaunch(CopyGradientKernel<<<numBlocks, numThreads, 0, *m_Stream>>>(
      m_Gradients.getDeviceArray().data() + slot * numAtoms,
      m_Context->getForces()->xyz(), m_Context->getForceStride(), numAtoms));

  cudaCheck(cudaStreamSynchronize(*m_Stream));

  return;
}
