// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/Timer.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/TimerHandle.h"
#include "apocharmm_c/detail/Validation.h"

#include "Timer.h"

#include <memory>
#include <string>

extern "C" apo_status apo_timer_create(apo_timer **out) {
  const char *function_name = "apo_timer_create";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::prepare_output_pointer<apo_timer>(out, function_name,
                                                           "out"));

        std::unique_ptr<apo_timer> handle(new apo_timer());
        handle->object = std::make_shared<Timer>();

        *out = handle.release();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" void apo_timer_destroy(apo_timer *timer) {
  const char *function_name = "apo_timer_destroy";
  apocharmm_c::guard_destroy(
      [timer](void) -> void {
        delete timer;
        return;
      },
      function_name);
  return;
}

extern "C" apo_status apo_timer_start(apo_timer *timer) {
  const char *function_name = "apo_timer_start";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        timer->object->start();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_stop(apo_timer *timer) {
  const char *function_name = "apo_timer_stop";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        timer->object->stop();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_reset(apo_timer *timer) {
  const char *function_name = "apo_timer_reset";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        timer->object->reset();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_is_running(bool *running,
                                           const apo_timer *timer) {
  const char *function_name = "apo_timer_is_running";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<bool>(
            running, function_name, "running"));

        *running = timer->object->isRunning();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_get_elapsed_time(double *elapsed_time,
                                                 const apo_timer *timer) {
  const char *function_name = "apo_timer_get_elapsed_time";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            elapsed_time, function_name, "elapsed_time"));

        *elapsed_time = timer->object->getElapsedTime();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_get_cpu_time(double *cpu_time,
                                             const apo_timer *timer) {
  const char *function_name = "apo_timer_get_cpu_time";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        APOCHARMM_C_RETURN_IF_ERROR(apocharmm_c::require_pointer<double>(
            cpu_time, function_name, "cpu_time"));

        *cpu_time = timer->object->getCpuTime();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status apo_timer_print(const apo_timer *timer,
                                      const char *label) {
  const char *function_name = "apo_timer_print";

  return apocharmm_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apocharmm_c::require_handle_object<apo_timer>(timer, function_name,
                                                          "Timer"));

        // A NULL label prints the line without a label, as an empty one does.
        timer->object->print((label == nullptr) ? std::string()
                                                : std::string(label));

        return APO_STATUS_OK;
      },
      function_name);
}
