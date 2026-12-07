// BEGINLICENSE
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: James E. Gonzales II
//
// ENDLICENSE

#include "apocharmm_c/CharmmParameters.h"
#include "apocharmm_c/detail/CharmmParametersHandle.h"
#include "apocharmm_c/detail/ErrorInternal.h"
#include "apocharmm_c/detail/Validation.h"

#include "CharmmParameters.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

extern "C" apo_status apo_charmm_parameters_create(apo_charmm_parameters **out,
                                                   const char *path) {
  const char *function_name = "apo_charmm_parameters_create";

  return apo_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apo_c::prepare_output_pointer<apo_charmm_parameters>(
                out, function_name, "out"));

        APOCHARMM_C_RETURN_IF_ERROR(
            apo_c::require_c_string(path, function_name, "path"));

        std::unique_ptr<apo_charmm_parameters> handle(
            new apo_charmm_parameters());
        handle->object =
            std::make_shared<CharmmParameters>(std::filesystem::path(path));

        *out = handle.release();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" apo_status
apo_charmm_parameters_create_from_files(apo_charmm_parameters **out,
                                        const char *const *paths,
                                        const size_t num_paths) {
  const char *function_name = "apo_charmm_parameters_create_from_files";

  return apo_c::guard(
      [&](void) -> apo_status {
        APOCHARMM_C_RETURN_IF_ERROR(
            apo_c::prepare_output_pointer<apo_charmm_parameters>(
                out, function_name, "out"));

        if (num_paths == 0) {
          return apo_c::invalid_argument(
              function_name, "paths must contain at least one parameter file");
        }

        APOCHARMM_C_RETURN_IF_ERROR(apo_c::require_pointer<const char *>(
            paths, function_name, "paths"));

        std::vector<std::filesystem::path> file_paths;
        file_paths.reserve(num_paths);

        for (size_t i = 0; i < num_paths; i++) {
          APOCHARMM_C_RETURN_IF_ERROR(
              apo_c::require_c_string(paths[i], function_name, "path"));
          file_paths.emplace_back(paths[i]);
        }

        std::unique_ptr<apo_charmm_parameters> handle(
            new apo_charmm_parameters());
        handle->object = std::make_shared<CharmmParameters>(file_paths);

        *out = handle.release();

        return APO_STATUS_OK;
      },
      function_name);
}

extern "C" void
apo_charmm_parameters_destroy(apo_charmm_parameters *parameters) {
  const char *function_name = "apo_charmm_parameters_destroy";
  apo_c::guard_destroy(
      [parameters](void) -> void {
        delete parameters;
        return;
      },
      function_name);
  return;
}
