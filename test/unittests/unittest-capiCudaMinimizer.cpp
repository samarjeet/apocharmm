// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "CharmmContext.h"
#include "CharmmCrd.h"
#include "CharmmPSF.h"
#include "CharmmParameters.h"
#include "apo_test_helpers.h"
#include "apocharmm_c/CharmmContext.h"
#include "apocharmm_c/CudaABNRMinimizer.h"
#include "apocharmm_c/CudaMinimizer.h"
#include "apocharmm_c/CudaSteepestDescentMinimizer.h"
#include "apocharmm_c/Enums.h"
#include "apocharmm_c/Error.h"
#include "apocharmm_c/Status.h"
#include "apocharmm_c/detail/CharmmContextHandle.h"
#include "apocharmm_c/detail/CudaABNRMinimizerHandle.h"
#include "apocharmm_c/detail/CudaSteepestDescentMinimizerHandle.h"
#include "apocharmm_c/detail/EnumConversion.h"
#include "catch.hpp"

#include <filesystem>
#include <limits>
#include <memory>
#include <string>

namespace {

apo_cuda_steepest_descent_minimizer *CreateMinimizer(void) {
  apo_cuda_steepest_descent_minimizer *minimizer = nullptr;

  const apo_status status =
      apo_cuda_steepest_descent_minimizer_create(&minimizer);

  REQUIRE(status == APO_STATUS_OK);
  REQUIRE(minimizer != nullptr);

  return minimizer;
}

apo_cuda_minimizer *
GetBaseMinimizer(apo_cuda_steepest_descent_minimizer *minimizer) {
  apo_cuda_minimizer *base = nullptr;

  const apo_status status =
      apo_cuda_steepest_descent_minimizer_as_cuda_minimizer(&base, minimizer);

  REQUIRE(status == APO_STATUS_OK);
  REQUIRE(base != nullptr);

  return base;
}

apo_charmm_context MakeContextHandle(void) {
  auto prm = std::make_shared<CharmmParameters>(apo_test::GetTopparDir() /
                                                "toppar_water_ions.str");
  auto psf =
      std::make_shared<CharmmPSF>(apo_test::GetDataDir() / "nacl_pair.psf");
  auto crd =
      std::make_shared<CharmmCrd>(apo_test::GetDataDir() / "nacl_pair.cor");

  apo_charmm_context context;
  context.object = std::make_shared<CharmmContext>(psf, prm);
  context.object->setBoxDimensions({50.0, 50.0, 50.0});
  context.object->setCoordinates(crd);

  return context;
}

} // namespace

TEST_CASE("CapiCudaSteepestDescentMinimizerConstructionAndDestruction") {
  SECTION("NullOutputPointer") {
    apo_status status = APO_STATUS_OK;

    CHECK_NOTHROW(status = apo_cuda_steepest_descent_minimizer_create(nullptr));

    apo_test::CheckStatusAndDiagnostic(
        status, APO_STATUS_INVALID_ARGUMENT,
        "apo_cuda_steepest_descent_minimizer_create: out pointer is NULL");
  }

  SECTION("BaseView") {
    apo_cuda_steepest_descent_minimizer *minimizer = CreateMinimizer();
    apo_cuda_minimizer *base = nullptr;

    apo_test::CheckStatusAndDiagnostic(
        apo_cuda_steepest_descent_minimizer_as_cuda_minimizer(nullptr,
                                                              minimizer),
        APO_STATUS_INVALID_ARGUMENT,
        "apo_cuda_steepest_descent_minimizer_as_cuda_minimizer: out pointer "
        "is NULL");
    apo_test::CheckStatusAndDiagnostic(
        apo_cuda_steepest_descent_minimizer_as_cuda_minimizer(&base, nullptr),
        APO_STATUS_INVALID_ARGUMENT,
        "apo_cuda_steepest_descent_minimizer_as_cuda_minimizer: "
        "CudaSteepestDescentMinimizer is NULL");
    CHECK(base == nullptr);

    CHECK(apo_cuda_steepest_descent_minimizer_as_cuda_minimizer(
              &base, minimizer) == APO_STATUS_OK);
    CHECK(base == &minimizer->base);
    CHECK(base->object == minimizer->object);

    CHECK_NOTHROW(apo_cuda_steepest_descent_minimizer_destroy(minimizer));
  }

  SECTION("DestroyIsNoThrow") {
    apo_cuda_steepest_descent_minimizer *minimizer = CreateMinimizer();

    CHECK_NOTHROW(apo_cuda_steepest_descent_minimizer_destroy(minimizer));
    CHECK_NOTHROW(apo_cuda_steepest_descent_minimizer_destroy(nullptr));
  }
}

TEST_CASE("CapiCudaMinimizerSettings") {
  const double infinity = std::numeric_limits<double>::infinity();
  const std::filesystem::path path = "tmp_capi_cuda_minimizer_settings.out";
  apo_test::RemoveIfExists(path);

  apo_cuda_steepest_descent_minimizer *minimizer = CreateMinimizer();
  apo_cuda_minimizer *base = GetBaseMinimizer(minimizer);
  apo_cuda_minimizer emptyMinimizer;

  double value = -1.0;
  int printFrequency = -1;

  CHECK(apo_cuda_minimizer_get_step_size(&value, base) == APO_STATUS_OK);
  CHECK(value == 0.02);
  CHECK(apo_cuda_minimizer_get_print_frequency(&printFrequency, base) ==
        APO_STATUS_OK);
  CHECK(printFrequency == 10);
  CHECK(apo_cuda_minimizer_get_energy_tolerance(&value, base) == APO_STATUS_OK);
  CHECK(value == 0.0);
  CHECK(apo_cuda_minimizer_get_gradient_tolerance(&value, base) ==
        APO_STATUS_OK);
  CHECK(value == 0.0);
  CHECK(apo_cuda_minimizer_get_step_tolerance(&value, base) == APO_STATUS_OK);
  CHECK(value == 0.0);

  CHECK(apo_cuda_minimizer_set_step_size(base, 0.05) == APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_set_print_frequency(base, 0) == APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_set_energy_tolerance(base, 1.0e-4) == APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_set_gradient_tolerance(base, 1.0e-3) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_set_step_tolerance(base, 1.0e-6) == APO_STATUS_OK);

  CHECK(apo_cuda_minimizer_get_step_size(&value, base) == APO_STATUS_OK);
  CHECK(value == 0.05);
  CHECK(apo_cuda_minimizer_get_print_frequency(&printFrequency, base) ==
        APO_STATUS_OK);
  CHECK(printFrequency == 0);
  CHECK(apo_cuda_minimizer_get_energy_tolerance(&value, base) == APO_STATUS_OK);
  CHECK(value == 1.0e-4);
  CHECK(apo_cuda_minimizer_get_gradient_tolerance(&value, base) ==
        APO_STATUS_OK);
  CHECK(value == 1.0e-3);
  CHECK(apo_cuda_minimizer_get_step_tolerance(&value, base) == APO_STATUS_OK);
  CHECK(value == 1.0e-6);

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_set_step_size(nullptr, 0.02),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_set_step_size: CudaMinimizer is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_set_step_size(&emptyMinimizer, 0.02),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_set_step_size: CudaMinimizer object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_get_step_size(nullptr, base),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_get_step_size: step_size is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_get_print_frequency(nullptr, base),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_get_print_frequency: print_frequency is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_get_energy_tolerance(nullptr, base),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_get_energy_tolerance: tolerance is NULL");

  apo_status status = APO_STATUS_OK;

  CHECK_NOTHROW(status = apo_cuda_minimizer_set_step_size(base, 0.0));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_set_step_size",
      "Minimization step size must be finite and positive; observed 0.000000",
      "src/CudaMinimizer.cu", "setStepSize");

  CHECK_NOTHROW(status = apo_cuda_minimizer_set_print_frequency(base, -1));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_set_print_frequency",
      "Minimization print frequency must not be negative; observed -1",
      "src/CudaMinimizer.cu", "setPrintFrequency");

  CHECK_NOTHROW(status =
                    apo_cuda_minimizer_set_energy_tolerance(base, infinity));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_set_energy_tolerance",
      "Minimization energy tolerance must be finite and non-negative; "
      "observed " +
          std::to_string(infinity),
      "src/CudaMinimizer.cu", "setEnergyTolerance");

  CHECK_NOTHROW(status = apo_cuda_minimizer_set_gradient_tolerance(base, -1.0));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_set_gradient_tolerance",
      "Minimization gradient tolerance must be finite and non-negative; "
      "observed -1.000000",
      "src/CudaMinimizer.cu", "setGradientTolerance");

  CHECK_NOTHROW(status = apo_cuda_minimizer_set_step_tolerance(base, -1.0));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_set_step_tolerance",
      "Minimization step tolerance must be finite and non-negative; observed "
      "-1.000000",
      "src/CudaMinimizer.cu", "setStepTolerance");

  // A NULL path selects standard output, and an empty one is rejected.
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_set_output_file(base, ""), APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_set_output_file: path is empty");

  CHECK(apo_cuda_minimizer_set_output_file(base, path.string().c_str()) ==
        APO_STATUS_OK);
  CHECK(minimizer->object->getOutputFile() == path);
  CHECK(std::filesystem::exists(path));

  CHECK(apo_cuda_minimizer_set_output_file(base, nullptr) == APO_STATUS_OK);
  CHECK(minimizer->object->getOutputFile().empty());

  CHECK_NOTHROW(apo_cuda_steepest_descent_minimizer_destroy(minimizer));
  apo_test::RemoveIfExists(path);
}

TEST_CASE("CapiCudaMinimizerMinimize") {
  const std::filesystem::path path = "tmp_capi_cuda_minimizer.out";
  apo_test::RemoveIfExists(path);

  apo_cuda_steepest_descent_minimizer *minimizer = CreateMinimizer();
  apo_cuda_minimizer *base = GetBaseMinimizer(minimizer);
  apo_charmm_context context = MakeContextHandle();
  apo_charmm_context emptyContext;

  apo_minimization_exit_reason reason =
      APO_MINIMIZATION_EXIT_REASON_ENERGY_TOLERANCE;
  apo_status status = APO_STATUS_OK;

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_minimize(nullptr, base, 1),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_minimize: exit_reason is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_minimize(&reason, nullptr, 1),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_minimize: CudaMinimizer is NULL");

  CHECK_NOTHROW(status = apo_cuda_minimizer_minimize(&reason, base, 0));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_minimize",
      "Number of minimization steps must be positive; observed 0",
      "src/CudaMinimizer.cu", "minimize");

  CHECK_NOTHROW(status = apo_cuda_minimizer_minimize(&reason, base, 1));
  apo_test::CheckNativeError(status, APO_STATUS_NOT_INITIALIZED,
                             "NotInitialized", "apo_cuda_minimizer_minimize",
                             "CharmmContext must be set before minimization",
                             "src/CudaMinimizer.cu", "minimize");
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_ENERGY_TOLERANCE);

  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_set_charmm_context(nullptr, &context),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_set_charmm_context: CudaMinimizer is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_set_charmm_context(base, &emptyContext),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_set_charmm_context: CharmmContext object is NULL");

  CHECK(apo_cuda_minimizer_set_charmm_context(base, &context) == APO_STATUS_OK);
  CHECK(base->context == context.object);
  CHECK(minimizer->object->getCharmmContext() == context.object);

  CHECK_NOTHROW(status = apo_cuda_minimizer_set_charmm_context(base, &context));
  apo_test::CheckNativeError(
      status, APO_STATUS_INVALID_ARGUMENT, "InvalidArgument",
      "apo_cuda_minimizer_set_charmm_context",
      "A CharmmContext object was already set for this CudaMinimizer.",
      "src/CudaMinimizer.cu", "setCharmmContext");

  CHECK(apo_cuda_minimizer_set_output_file(base, path.string().c_str()) ==
        APO_STATUS_OK);

  CHECK(apo_cuda_minimizer_minimize(&reason, base, 5) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_STEP_LIMIT);

  // Only the completed call counts; the failed ones above add nothing.
  double wallTime = 0.0;
  double totalWallTime = 0.0;
  REQUIRE(apo_cuda_minimizer_get_minimization_wall_time(&wallTime, base) ==
          APO_STATUS_OK);
  REQUIRE(apo_cuda_minimizer_get_total_minimization_wall_time(
              &totalWallTime, base) == APO_STATUS_OK);
  CHECK(wallTime > 0.0);
  CHECK(totalWallTime == wallTime);
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_get_minimization_wall_time(nullptr, base),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_get_minimization_wall_time: wall_time is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_minimizer_get_total_minimization_wall_time(&wallTime, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_minimizer_get_total_minimization_wall_time: CudaMinimizer is "
      "NULL");

  CHECK(apo_cuda_minimizer_set_step_tolerance(base, 1.0) == APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_minimize(&reason, base, 5) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_STEP_TOLERANCE);

  CHECK(apo_cuda_minimizer_set_gradient_tolerance(base, 1.0e6) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_minimize(&reason, base, 5) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_GRADIENT_TOLERANCE);

  CHECK(apo_cuda_minimizer_set_energy_tolerance(base, 1.0e6) == APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_minimize(&reason, base, 5) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_ENERGY_TOLERANCE);

  CHECK_NOTHROW(apo_cuda_steepest_descent_minimizer_destroy(minimizer));
  apo_test::RemoveIfExists(path);
}

TEST_CASE("CapiMinimizationExitReasonConversion") {
  const char *functionName = "CapiMinimizationExitReasonConversion";
  apo_minimization_exit_reason reason =
      APO_MINIMIZATION_EXIT_REASON_ENERGY_TOLERANCE;

  CHECK(apocharmm_c::from_minimization_exit_reason(
            &reason, MinimizationExitReason::STEP_LIMIT, functionName) ==
        APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_STEP_LIMIT);

  CHECK(apocharmm_c::from_minimization_exit_reason(
            &reason, MinimizationExitReason::GRADIENT_TOLERANCE,
            functionName) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_GRADIENT_TOLERANCE);

  CHECK(apocharmm_c::from_minimization_exit_reason(
            &reason, MinimizationExitReason::STEP_TOLERANCE, functionName) ==
        APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_STEP_TOLERANCE);

  CHECK(apocharmm_c::from_minimization_exit_reason(
            &reason, MinimizationExitReason::ENERGY_TOLERANCE, functionName) ==
        APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_ENERGY_TOLERANCE);

  CHECK(apocharmm_c::from_minimization_exit_reason(
            &reason, MinimizationExitReason::ITERATION_LIMIT, functionName) ==
        APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_ITERATION_LIMIT);

  CHECK(apocharmm_c::from_minimization_exit_reason(
            &reason, MinimizationExitReason::STEP_SIZE_UNDERFLOW,
            functionName) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_STEP_SIZE_UNDERFLOW);

  // The C values are the ones of the C ABI header.
  CHECK(static_cast<int>(APO_MINIMIZATION_EXIT_REASON_STEP_LIMIT) == 0);
  CHECK(static_cast<int>(APO_MINIMIZATION_EXIT_REASON_GRADIENT_TOLERANCE) == 1);
  CHECK(static_cast<int>(APO_MINIMIZATION_EXIT_REASON_STEP_TOLERANCE) == 2);
  CHECK(static_cast<int>(APO_MINIMIZATION_EXIT_REASON_ENERGY_TOLERANCE) == 3);
  CHECK(static_cast<int>(APO_MINIMIZATION_EXIT_REASON_ITERATION_LIMIT) == 4);
  CHECK(static_cast<int>(APO_MINIMIZATION_EXIT_REASON_STEP_SIZE_UNDERFLOW) ==
        5);
}

TEST_CASE("CapiCudaABNRMinimizer") {
  apo_status status = APO_STATUS_OK;

  CHECK_NOTHROW(status = apo_cuda_abnr_minimizer_create(nullptr));
  apo_test::CheckStatusAndDiagnostic(
      status, APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_abnr_minimizer_create: out pointer is NULL");

  apo_cuda_abnr_minimizer *minimizer = nullptr;
  REQUIRE(apo_cuda_abnr_minimizer_create(&minimizer) == APO_STATUS_OK);
  REQUIRE(minimizer != nullptr);

  apo_cuda_minimizer *base = nullptr;
  apo_test::CheckStatusAndDiagnostic(
      apo_cuda_abnr_minimizer_as_cuda_minimizer(&base, nullptr),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_cuda_abnr_minimizer_as_cuda_minimizer: CudaABNRMinimizer is NULL");
  CHECK(base == nullptr);

  REQUIRE(apo_cuda_abnr_minimizer_as_cuda_minimizer(&base, minimizer) ==
          APO_STATUS_OK);
  CHECK(base == &minimizer->base);
  CHECK(base->object == minimizer->object);

  const std::filesystem::path path = "tmp_capi_cuda_abnr_minimizer.out";
  apo_test::RemoveIfExists(path);

  apo_charmm_context context = MakeContextHandle();
  apo_minimization_exit_reason reason = APO_MINIMIZATION_EXIT_REASON_STEP_LIMIT;

  CHECK(apo_cuda_minimizer_set_charmm_context(base, &context) == APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_set_output_file(base, path.string().c_str()) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_set_gradient_tolerance(base, 1.0e6) ==
        APO_STATUS_OK);
  CHECK(apo_cuda_minimizer_minimize(&reason, base, 5) == APO_STATUS_OK);
  CHECK(reason == APO_MINIMIZATION_EXIT_REASON_GRADIENT_TOLERANCE);

  CHECK_NOTHROW(apo_cuda_abnr_minimizer_destroy(minimizer));
  CHECK_NOTHROW(apo_cuda_abnr_minimizer_destroy(nullptr));
  apo_test::RemoveIfExists(path);
}
