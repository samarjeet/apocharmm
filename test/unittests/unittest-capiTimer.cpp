// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apo_test_helpers.h"
#include "apocharmm_c/Error.h"
#include "apocharmm_c/Status.h"
#include "apocharmm_c/Timer.h"
#include "apocharmm_c/TimerProfile.h"
#include "apocharmm_c/detail/TimerHandle.h"
#include "catch.hpp"

#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>
#include <streambuf>
#include <string>

namespace {

struct TimerDeleter {
  void operator()(apo_timer *timer) const noexcept {
    apo_timer_destroy(timer);
    return;
  }
};

using TimerHandle = std::unique_ptr<apo_timer, TimerDeleter>;

TimerHandle MakeTimer(void) {
  apo_timer *timer = nullptr;

  REQUIRE(apo_timer_create(&timer) == APO_STATUS_OK);
  REQUIRE(timer != nullptr);

  return TimerHandle(timer);
}

// Sends std::cout to a string while the object lives.
class CoutCapture {
public:
  CoutCapture(void)
      : m_Output(), m_Previous(std::cout.rdbuf(m_Output.rdbuf())) {}

  ~CoutCapture(void) { std::cout.rdbuf(m_Previous); }

  std::string str(void) const { return m_Output.str(); }

private:
  std::ostringstream m_Output;
  std::streambuf *m_Previous;
};

// Busy-waits, so the interval has both elapsed and processor time.
void SpinFor(const double seconds) {
  const std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  std::chrono::duration<double> elapsed(0.0);

  while (elapsed.count() < seconds)
    elapsed = std::chrono::steady_clock::now() - start;

  return;
}

} // namespace

TEST_CASE("CapiTimerConstructionAndDestruction") {
  SECTION("NullOutputPointer") {
    apo_test::CheckStatusAndDiagnostic(apo_timer_create(nullptr),
                                       APO_STATUS_INVALID_ARGUMENT,
                                       "apo_timer_create: out pointer is NULL");
  }

  SECTION("CreatesAStoppedTimer") {
    TimerHandle timer = MakeTimer();
    CHECK(std::string(apo_last_error()).empty() == true);

    bool running = true;
    double elapsedTime = -1.0;
    double cpuTime = -1.0;
    CHECK(apo_timer_is_running(&running, timer.get()) == APO_STATUS_OK);
    CHECK(apo_timer_get_elapsed_time(&elapsedTime, timer.get()) ==
          APO_STATUS_OK);
    CHECK(apo_timer_get_cpu_time(&cpuTime, timer.get()) == APO_STATUS_OK);
    CHECK(running == false);
    CHECK(elapsedTime == 0.0);
    CHECK(cpuTime == 0.0);
  }

  SECTION("DestroyIsNoThrow") {
    CHECK_NOTHROW(apo_timer_destroy(nullptr));

    apo_timer *timer = nullptr;
    REQUIRE(apo_timer_create(&timer) == APO_STATUS_OK);
    CHECK_NOTHROW(apo_timer_destroy(timer));
  }
}

TEST_CASE("CapiTimerValidation") {
  TimerHandle timer = MakeTimer();
  apo_timer emptyTimer;
  bool running = false;
  double seconds = 0.0;

  apo_test::CheckStatusAndDiagnostic(apo_timer_start(nullptr),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_start: Timer is NULL");
  apo_test::CheckStatusAndDiagnostic(apo_timer_start(&emptyTimer),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_start: Timer object is NULL");
  apo_test::CheckStatusAndDiagnostic(apo_timer_stop(nullptr),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_stop: Timer is NULL");
  apo_test::CheckStatusAndDiagnostic(apo_timer_reset(&emptyTimer),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_reset: Timer object is NULL");
  apo_test::CheckStatusAndDiagnostic(apo_timer_print(nullptr, "Heating"),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_print: Timer is NULL");

  apo_test::CheckStatusAndDiagnostic(apo_timer_is_running(&running, nullptr),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_is_running: Timer is NULL");
  apo_test::CheckStatusAndDiagnostic(apo_timer_is_running(nullptr, timer.get()),
                                     APO_STATUS_INVALID_ARGUMENT,
                                     "apo_timer_is_running: running is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_timer_get_elapsed_time(nullptr, timer.get()),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_timer_get_elapsed_time: elapsed_time is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_timer_get_elapsed_time(&seconds, &emptyTimer),
      APO_STATUS_INVALID_ARGUMENT,
      "apo_timer_get_elapsed_time: Timer object is NULL");
  apo_test::CheckStatusAndDiagnostic(
      apo_timer_get_cpu_time(nullptr, timer.get()), APO_STATUS_INVALID_ARGUMENT,
      "apo_timer_get_cpu_time: cpu_time is NULL");
}

TEST_CASE("CapiTimerAccumulatesIntervals") {
  TimerHandle timer = MakeTimer();
  bool running = false;
  double elapsedTime = 0.0;
  double cpuTime = 0.0;

  REQUIRE(apo_timer_start(timer.get()) == APO_STATUS_OK);
  REQUIRE(apo_timer_is_running(&running, timer.get()) == APO_STATUS_OK);
  CHECK(running == true);
  SpinFor(0.02);

  // A second start keeps the first start time.
  REQUIRE(apo_timer_start(timer.get()) == APO_STATUS_OK);
  SpinFor(0.02);
  REQUIRE(apo_timer_stop(timer.get()) == APO_STATUS_OK);
  REQUIRE(apo_timer_is_running(&running, timer.get()) == APO_STATUS_OK);
  CHECK(running == false);

  REQUIRE(apo_timer_get_elapsed_time(&elapsedTime, timer.get()) ==
          APO_STATUS_OK);
  REQUIRE(apo_timer_get_cpu_time(&cpuTime, timer.get()) == APO_STATUS_OK);
  CHECK(elapsedTime >= 0.04);
  CHECK(cpuTime > 0.0);

  // A second stop adds nothing.
  REQUIRE(apo_timer_stop(timer.get()) == APO_STATUS_OK);
  double elapsedTimeAfterStop = 0.0;
  REQUIRE(apo_timer_get_elapsed_time(&elapsedTimeAfterStop, timer.get()) ==
          APO_STATUS_OK);
  CHECK(elapsedTimeAfterStop == elapsedTime);

  REQUIRE(apo_timer_reset(timer.get()) == APO_STATUS_OK);
  REQUIRE(apo_timer_get_elapsed_time(&elapsedTime, timer.get()) ==
          APO_STATUS_OK);
  REQUIRE(apo_timer_get_cpu_time(&cpuTime, timer.get()) == APO_STATUS_OK);
  CHECK(elapsedTime == 0.0);
  CHECK(cpuTime == 0.0);
}

TEST_CASE("CapiTimerPrint") {
  TimerHandle timer = MakeTimer();

  // Catch2 reports to std::cout, so the checks follow the capture.
  apo_status labeledStatus = APO_STATUS_RUNTIME_ERROR;
  apo_status nullLabelStatus = APO_STATUS_RUNTIME_ERROR;
  apo_status emptyLabelStatus = APO_STATUS_RUNTIME_ERROR;
  std::string output;
  {
    CoutCapture capture;
    labeledStatus = apo_timer_print(timer.get(), "Heating");
    nullLabelStatus = apo_timer_print(timer.get(), nullptr);
    emptyLabelStatus = apo_timer_print(timer.get(), "");
    output = capture.str();
  }

  CHECK(labeledStatus == APO_STATUS_OK);
  CHECK(nullLabelStatus == APO_STATUS_OK);
  CHECK(emptyLabelStatus == APO_STATUS_OK);
  CHECK(output ==
        " TIMER> Heating: ELAPSED TIME= 0.00 MILLISECONDS  CPU TIME= 0.00 "
        "MILLISECONDS\n"
        " TIMER> ELAPSED TIME= 0.00 MILLISECONDS  CPU TIME= 0.00 "
        "MILLISECONDS\n"
        " TIMER> ELAPSED TIME= 0.00 MILLISECONDS  CPU TIME= 0.00 "
        "MILLISECONDS\n");
}

TEST_CASE("CapiTimerProfileReport") {
  bool enabled = true;

  apo_test::CheckStatusAndDiagnostic(
      apo_timer_profile_is_report_enabled(nullptr), APO_STATUS_INVALID_ARGUMENT,
      "apo_timer_profile_is_report_enabled: enabled is NULL");

  // A program that has not enabled the report prints none at exit.
  REQUIRE(apo_timer_profile_is_report_enabled(&enabled) == APO_STATUS_OK);
  CHECK(enabled == false);

  REQUIRE(apo_timer_profile_set_report_enabled(true) == APO_STATUS_OK);
  REQUIRE(apo_timer_profile_is_report_enabled(&enabled) == APO_STATUS_OK);
  CHECK(enabled == true);

  // An explicit report keeps the report at exit.
  apo_status printStatus = APO_STATUS_RUNTIME_ERROR;
  std::string report;
  {
    CoutCapture capture;
    printStatus = apo_timer_profile_print_report();
    report = capture.str();
  }
  CHECK(printStatus == APO_STATUS_OK);
  CHECK(report.rfind("$$$$$$  New timer profile $$$$$\n", 0) == 0);
  CHECK(report.find("$$$$$ JOB ACCOUNTING INFORMATION $$$$$") !=
        std::string::npos);
  REQUIRE(apo_timer_profile_is_report_enabled(&enabled) == APO_STATUS_OK);
  CHECK(enabled == true);

  // This executable prints no report at exit.
  REQUIRE(apo_timer_profile_set_report_enabled(false) == APO_STATUS_OK);
  REQUIRE(apo_timer_profile_is_report_enabled(&enabled) == APO_STATUS_OK);
  CHECK(enabled == false);
  CHECK(std::string(apo_last_error()).empty() == true);
}
