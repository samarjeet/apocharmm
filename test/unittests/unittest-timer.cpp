// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "ApoCharmmError.h"
#include "Timer.h"
#include "TimerProfile.h"
#include "apo_test_helpers.h"
#include "catch.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>

namespace {

constexpr const char *SEPARATOR =
    " --------------------------------------------------------------\n";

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

std::string CaptureReport(void) {
  CoutCapture capture;
  TimerProfile::printReport();
  return capture.str();
}

// Returns the time column of a profile row, or -1 when the row is absent.
double ReadRowTime(const std::string &report, const std::string &label) {
  std::istringstream lines(report);
  std::string line;

  while (std::getline(lines, line)) {
    const std::size_t position = line.find(label + " ");
    if (position != std::string::npos &&
        line.find_first_not_of(' ') == position &&
        line.find(" Other: ") != std::string::npos)
      return std::stod(line.substr(position + 20));
  }

  return -1.0;
}

std::size_t CountOccurrences(const std::string &text,
                             const std::string &pattern) {
  std::size_t count = 0;
  for (std::size_t position = text.find(pattern); position != std::string::npos;
       position = text.find(pattern, position + pattern.size()))
    count++;

  return count;
}

} // namespace

TEST_CASE("TimerAccumulatesIntervals") {
  Timer timer;

  CHECK(timer.isRunning() == false);
  CHECK(timer.getElapsedTime() == 0.0);
  CHECK(timer.getCpuTime() == 0.0);

  // A stop while the timer is stopped adds nothing.
  timer.stop();
  CHECK(timer.getElapsedTime() == 0.0);

  timer.start();
  CHECK(timer.isRunning() == true);
  SpinFor(0.02);

  // The getters include the running interval.
  CHECK(timer.getElapsedTime() >= 0.02);
  CHECK(timer.getCpuTime() > 0.0);

  // A second start keeps the first start time.
  timer.start();
  SpinFor(0.02);
  timer.stop();
  CHECK(timer.isRunning() == false);

  const double elapsedTime = timer.getElapsedTime();
  const double cpuTime = timer.getCpuTime();
  CHECK(elapsedTime >= 0.04);

  // A second stop adds nothing.
  timer.stop();
  CHECK(timer.getElapsedTime() == elapsedTime);
  CHECK(timer.getCpuTime() == cpuTime);

  // The next interval adds to the earlier ones.
  timer.start();
  SpinFor(0.02);
  timer.stop();
  CHECK(timer.getElapsedTime() >= elapsedTime + 0.02);
  CHECK(timer.getCpuTime() > cpuTime);

  timer.reset();
  CHECK(timer.isRunning() == false);
  CHECK(timer.getElapsedTime() == 0.0);
  CHECK(timer.getCpuTime() == 0.0);

  // A reset also stops a running timer.
  timer.start();
  timer.reset();
  CHECK(timer.isRunning() == false);
  CHECK(timer.getElapsedTime() == 0.0);
}

TEST_CASE("TimerFormatsDurations") {
  CHECK(Timer::formatDuration(60000.0) == "16 HOURS 40 MINUTES 0.00 SECONDS");
  CHECK(Timer::formatDuration(3600.0) == "1 HOUR 0 MINUTES 0.00 SECONDS");
  CHECK(Timer::formatDuration(3661.0) == "1 HOUR 1 MINUTE 1.00 SECONDS");
  CHECK(Timer::formatDuration(125.3) == "2 MINUTES 5.30 SECONDS");
  CHECK(Timer::formatDuration(12.34) == "12.34 SECONDS");
  CHECK(Timer::formatDuration(1.0) == "1.00 SECONDS");
  CHECK(Timer::formatDuration(0.85025) == "850.25 MILLISECONDS");
  CHECK(Timer::formatDuration(0.0) == "0.00 MILLISECONDS");

  // The units follow the value rounded to the printed decimals.
  CHECK(Timer::formatDuration(59.999) == "1 MINUTE 0.00 SECONDS");
  CHECK(Timer::formatDuration(3599.999) == "1 HOUR 0 MINUTES 0.00 SECONDS");
  CHECK(Timer::formatDuration(0.9999999) == "1.00 SECONDS");
  CHECK(Timer::formatDuration(0.999994) == "999.99 MILLISECONDS");

  apo_test::CheckApoCharmmError(
      []() { static_cast<void>(Timer::formatDuration(-1.0)); },
      ApoCharmmErrorCode::InvalidArgument,
      "Duration must be finite and non-negative; observed -1.000000");

  const double infinity = std::numeric_limits<double>::infinity();
  apo_test::CheckApoCharmmError(
      [infinity]() { static_cast<void>(Timer::formatDuration(infinity)); },
      ApoCharmmErrorCode::InvalidArgument,
      "Duration must be finite and non-negative; observed " +
          std::to_string(infinity));
}

TEST_CASE("TimerPrintsLabeledAndUnlabeledLines") {
  const Timer timer;

  // Catch2 reports to std::cout, so the checks follow the capture.
  std::string output;
  {
    CoutCapture capture;
    timer.print("Heating");
    timer.print();
    output = capture.str();
  }

  CHECK(output ==
        " TIMER> Heating: ELAPSED TIME= 0.00 MILLISECONDS  CPU TIME= 0.00 "
        "MILLISECONDS\n"
        " TIMER> ELAPSED TIME= 0.00 MILLISECONDS  CPU TIME= 0.00 "
        "MILLISECONDS\n");
}

TEST_CASE("TimerProfileTurnsTheReportOnAndOff") {
  // A C++ program prints the report only after it enables it.
  CHECK(TimerProfile::isReportEnabled() == false);

  TimerProfile::setReportEnabled(true);
  CHECK(TimerProfile::isReportEnabled() == true);

  // An explicit report keeps the report at exit.
  const std::string report = CaptureReport();
  CHECK(report.empty() == false);
  CHECK(TimerProfile::isReportEnabled() == true);

  // This executable prints no report at exit.
  TimerProfile::setReportEnabled(false);
  CHECK(TimerProfile::isReportEnabled() == false);
}

TEST_CASE("TimerProfileReport") {
  const std::string separator = SEPARATOR;

  // The profile is shared by the whole executable, and no other test case
  // adds time to a row, so the first report has only the total time.
  std::string report = CaptureReport();
  CHECK(report.rfind("$$$$$$  New timer profile $$$$$\n", 0) == 0);
  CHECK(ReadRowTime(report, "Total time") >= 0.0);
  CHECK(ReadRowTime(report, "Setup") < 0.0);
  CHECK(ReadRowTime(report, "Dynamics total") < 0.0);
  CHECK(ReadRowTime(report, "Minimization total") < 0.0);
  CHECK(report.find("steps,") == std::string::npos);
  CHECK(CountOccurrences(report, separator) == 1);
  CHECK(report.find("                    $$$$$ JOB ACCOUNTING INFORMATION "
                    "$$$$$\n"
                    "                     ELAPSED TIME: ") !=
        std::string::npos);
  CHECK(report.find("\n                         CPU TIME: ") !=
        std::string::npos);

  // A set-up call that fails partway counts nothing, and a row without
  // measured time is left out.
  apo_test::CheckApoCharmmError(
      []() {
        const TimerProfile::Scope scope(TimerProfile::Row::MinimizerSetup);
        APOCHARMM_THROW(ApoCharmmErrorCode::Runtime,
                        "Deliberate set-up failure");
      },
      ApoCharmmErrorCode::Runtime, "Deliberate set-up failure");
  TimerProfile::addTime(TimerProfile::Row::MinimizerSetup, 0.0);
  report = CaptureReport();
  CHECK(ReadRowTime(report, "Minimizer setup") < 0.0);
  CHECK(ReadRowTime(report, "Setup") < 0.0);

  // A call inside a call of another row pauses the outer call.
  {
    const TimerProfile::Scope outer(TimerProfile::Row::ContextSetup);
    {
      const TimerProfile::Scope inner(TimerProfile::Row::InputFiles);
      SpinFor(0.06);
    }
    SpinFor(0.01);
  }
  report = CaptureReport();
  CHECK(ReadRowTime(report, "Input files") >= 0.05);
  CHECK(ReadRowTime(report, "Context setup") >= 0.005);
  CHECK(ReadRowTime(report, "Context setup") < 0.05);

  // A call inside a call of the same row counts once.
  {
    const TimerProfile::Scope outer(TimerProfile::Row::IntegratorSetup);
    {
      const TimerProfile::Scope inner(TimerProfile::Row::IntegratorSetup);
      SpinFor(0.06);
    }
  }
  report = CaptureReport();
  CHECK(ReadRowTime(report, "Integrator setup") >= 0.05);
  CHECK(ReadRowTime(report, "Integrator setup") < 0.11);

  // Setup is the sum of its rows, each rounded to two decimals.
  const double setupRows = ReadRowTime(report, "Input files") +
                           ReadRowTime(report, "Context setup") +
                           ReadRowTime(report, "Integrator setup");
  CHECK(std::abs(ReadRowTime(report, "Setup") - setupRows) <= 0.02);

  // A row that the profile does not list is rejected.
  const TimerProfile::Row unknownRow = static_cast<TimerProfile::Row>(99);
  apo_test::CheckApoCharmmError(
      [unknownRow]() { TimerProfile::addTime(unknownRow, 1.0); },
      ApoCharmmErrorCode::InvalidArgument, "Timer profile has no row 99");
  apo_test::CheckApoCharmmError(
      [unknownRow]() { const TimerProfile::Scope scope(unknownRow); },
      ApoCharmmErrorCode::InvalidArgument, "Timer profile has no row 99");

  // Completed propagate() calls of two integrators of one class and one of
  // another, numbered within their class in the order of their first call.
  int first = -1;
  int second = -1;
  int other = -1;
  TimerProfile::addPropagation(first, "CudaTestIntegrator", 500000, 1000.0,
                               432.0);
  TimerProfile::addPropagation(other, "CudaOtherIntegrator", 100, 0.2, 0.5);
  TimerProfile::addPropagation(second, "CudaTestIntegrator", 250000, 500.0,
                               432.0);
  TimerProfile::addPropagation(first, "CudaTestIntegrator", 500000, 1000.0,
                               432.0);
  CHECK(first == 0);
  CHECK(other == 1);
  CHECK(second == 2);

  // The rows of those calls and of a minimization.
  TimerProfile::addTime(TimerProfile::Row::Dynamics, 1296.5);
  TimerProfile::addTime(TimerProfile::Row::Output, 2.5);
  TimerProfile::addTime(TimerProfile::Row::Minimization, 2.25);

  int missing = 3;
  apo_test::CheckApoCharmmError(
      [&missing]() {
        TimerProfile::addPropagation(missing, "CudaTestIntegrator", 1, 0.002,
                                     1.0);
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Timer profile has no integrator record 3");

  // Invalid arguments change nothing.
  int unnamed = -1;
  apo_test::CheckApoCharmmError(
      [&unnamed]() {
        TimerProfile::addPropagation(unnamed, nullptr, 1, 0.002, 1.0);
      },
      ApoCharmmErrorCode::InvalidArgument, "Integrator name must not be null");
  apo_test::CheckApoCharmmError(
      [&unnamed]() {
        TimerProfile::addPropagation(unnamed, "CudaTestIntegrator", 0, 0.0,
                                     0.0);
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Number of steps must be positive; observed 0");
  apo_test::CheckApoCharmmError(
      [&unnamed]() {
        TimerProfile::addPropagation(unnamed, "CudaTestIntegrator", 1, -1.0,
                                     1.0);
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Simulated time must be non-negative; observed -1.000000");
  apo_test::CheckApoCharmmError(
      [&unnamed]() {
        TimerProfile::addPropagation(unnamed, "CudaTestIntegrator", 1, 0.002,
                                     -1.0);
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Wall time must be non-negative; observed -1.000000");
  const double notANumber = std::numeric_limits<double>::quiet_NaN();
  apo_test::CheckApoCharmmError(
      [&unnamed, notANumber]() {
        TimerProfile::addPropagation(unnamed, "CudaTestIntegrator", 1,
                                     notANumber, 1.0);
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Simulated time must be non-negative; observed " +
          std::to_string(notANumber));
  CHECK(unnamed == -1);
  apo_test::CheckApoCharmmError(
      []() { TimerProfile::addTime(TimerProfile::Row::Minimization, -1.0); },
      ApoCharmmErrorCode::InvalidArgument,
      "Time must be non-negative; observed -1.000000");
  apo_test::CheckApoCharmmError(
      [notANumber]() {
        TimerProfile::addTime(TimerProfile::Row::Minimization, notANumber);
      },
      ApoCharmmErrorCode::InvalidArgument,
      "Time must be non-negative; observed " + std::to_string(notANumber));

  const std::string dynamicsRows =
      "      Output                          2.50 Other:            0.00\n"
      "   Dynamics total               1296.50 Other:         1294.00\n";
  const std::string minimizationRow =
      "   Minimization total              2.25 Other:            0.00\n";
  const std::string throughputLines =
      " CudaTestIntegrator 1: 1000000 steps, 2.000 ns simulated, "
      "200.0 ns/day\n"
      " CudaOtherIntegrator 1: 100 steps, 0.000 ns simulated, 34.6 ns/day\n"
      " CudaTestIntegrator 2: 250000 steps, 0.500 ns simulated, "
      "100.0 ns/day\n"
      " Dynamics total: 1250100 steps, 2.500 ns simulated, 166.6 ns/day\n";

  report = CaptureReport();
  CHECK(report.find(dynamicsRows + separator) != std::string::npos);
  CHECK(report.find(minimizationRow + separator) != std::string::npos);
  CHECK(report.find(separator + throughputLines + separator) !=
        std::string::npos);

  // Each group's rows come before the group, and a dashed line ends each
  // group and separates the sections.
  CHECK(report.find("      Input files ") < report.find("   Setup "));
  CHECK(report.find("   Setup ") < report.find("      Output "));
  CHECK(report.find("   Dynamics total ") <
        report.find("   Minimization total "));
  CHECK(report.find("   Minimization total ") < report.find(" Total time "));
  CHECK(report.find(" Total time ") < report.find(throughputLines));
  CHECK(report.find(throughputLines) <
        report.find("$$$$$ JOB ACCOUNTING INFORMATION $$$$$"));
  CHECK(CountOccurrences(report, separator) == 5);

  // Threads update the profile at the same time, each with its own set-up
  // calls and its own integrator, and no update is lost.
  std::array<int, 4> threadIndexes = {-1, -1, -1, -1};
  std::array<std::thread, 4> threads;
  for (std::size_t i = 0; i < threads.size(); i++) {
    threads[i] = std::thread([&threadIndex = threadIndexes[i]]() {
      for (int call = 0; call < 1000; call++) {
        {
          const TimerProfile::Scope outer(TimerProfile::Row::ContextSetup);
          const TimerProfile::Scope inner(TimerProfile::Row::InputFiles);
        }
        TimerProfile::addTime(TimerProfile::Row::Dynamics, 0.02);
        TimerProfile::addTime(TimerProfile::Row::Output, 0.01);
        TimerProfile::addPropagation(threadIndex, "CudaThreadIntegrator", 1,
                                     0.002, 0.02);
      }
    });
  }
  for (std::thread &thread : threads)
    thread.join();

  const std::string threadDynamicsRows =
      "      Output                         42.50 Other:            0.00\n"
      "   Dynamics total               1376.50 Other:         1334.00\n";
  const std::string threadTotalLine =
      " Dynamics total: 1254100 steps, 2.508 ns simulated, 157.4 ns/day\n";

  report = CaptureReport();
  for (int number = 1; number <= 4; number++)
    CHECK(report.find(" CudaThreadIntegrator " + std::to_string(number) +
                      ": 1000 steps, 0.002 ns simulated, 8.6 ns/day\n") !=
          std::string::npos);
  CHECK(report.find(" CudaThreadIntegrator 5:") == std::string::npos);
  CHECK(report.find(threadDynamicsRows) != std::string::npos);
  CHECK(report.find(threadTotalLine) != std::string::npos);

  // A call inside a call of its group row counts toward both.
  {
    const TimerProfile::Scope outer(TimerProfile::Row::Dynamics);
    {
      const TimerProfile::Scope inner(TimerProfile::Row::Output);
      SpinFor(0.06);
    }
  }
  report = CaptureReport();
  CHECK(ReadRowTime(report, "Output") >= 42.55);
  CHECK(ReadRowTime(report, "Dynamics total") >= 1376.55);

  // A report does not change the setting.
  CHECK(TimerProfile::isReportEnabled() == false);
}
