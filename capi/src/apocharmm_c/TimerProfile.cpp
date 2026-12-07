// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/TimerProfile.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/Validation.h"

#include "TimerProfile.h"

extern "C" apo_status apo_timer_profile_set_report_enabled(const bool enabled) {
  const char *function_name = "apo_timer_profile_set_report_enabled";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        TimerProfile::setReportEnabled(enabled);
        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_profile_is_report_enabled(bool *enabled) {
  const char *function_name = "apo_timer_profile_is_report_enabled";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<bool>(
            enabled, function_name, "enabled"));

        *enabled = TimerProfile::isReportEnabled();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_profile_print_report(void) {
  const char *function_name = "apo_timer_profile_print_report";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        TimerProfile::printReport();
        return APO_STATUS_OK;
      },
      function_name);
}
