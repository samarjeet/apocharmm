add_library(apocharmm_c SHARED
  # C ABI utility
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/Error.cpp

  # Timing
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/Timer.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/TimerProfile.cpp

  # Atom selections
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/AtomReference.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/AtomSelection.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/AtomSelector.cpp

  # Manager objects
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CharmmContext.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/ForceManager.cpp

  # Primary objects
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CharmmCrd.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CharmmParameters.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CharmmPsf.cpp

  # Forces and restraints
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/HarmonicRestraintForce.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/HarmonicCenterOfMassRestraintForce.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/DistanceRestraintForce.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/GeometricRestraintForce.cpp

  # Integrators
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaIntegrator.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaLeapFrogIntegrator.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaLangevinPistonIntegrator.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaLangevinThermostatIntegrator.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaNoseHooverIntegrator.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaVelocityVerletIntegrator.cpp

  # Minimizers
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaMinimizer.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaABNRMinimizer.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/CudaSteepestDescentMinimizer.cpp

  # Subscribers
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/Subscriber.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/DcdSubscriber.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/RestartSubscriber.cpp
  ${apoCHARMM_SOURCE_DIR}/capi/src/apocharmm_c/DynaSubscriber.cpp
)

target_include_directories(apocharmm_c
  PUBLIC
  ${apoCHARMM_SOURCE_DIR}/capi/include
  PRIVATE
  ${apoCHARMM_SOURCE_DIR}/capi/private_include
)

target_link_libraries(apocharmm_c PRIVATE
  apoCHARMMlib
  CUDA::cudart
)

target_compile_definitions(apocharmm_c PRIVATE
  APOCHARMM_C_BUILD
)

set_target_properties(apocharmm_c PROPERTIES
  OUTPUT_NAME apocharmm_c
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE ON
  CUDA_RUNTIME_LIBRARY SHARED
)
