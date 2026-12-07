# BEGINLICENSE
# This file is part of apoCHARMM, which is distributed under the BSD 3-clause
# license, as described in the LICENSE file in the top level directory of this
# project.
#
# Author: James E. Gonzales II
#
# ENDLICENSE

from .error import (
    ApoCharmmError,
    APO_STATUS_OK,
    APO_STATUS_INVALID_ARGUMENT,
    APO_STATUS_RUNTIME_ERROR,
    APO_STATUS_CUDA_ERROR,
    APO_STATUS_NOT_INITIALIZED,
    APO_STATUS_NOT_IMPLEMENTED,
)

from .enums import (
    CrystalType,
    DistanceRestraintCondition,
    GeometricRestraintActivation,
    GeometricRestraintSelectionMode,
    MinimizationExitReason,
    PeriodicBoundaryCondition,
    VdwType,
)

from .atom_reference import AtomReference
from .atom_selection import AtomSelection
from .atom_selector import AtomSelector

from .charmm_context import CharmmContext
from .force_manager import ForceManager

from .charmm_crd import CharmmCrd
from .charmm_parameters import CharmmParameters
from .charmm_psf import CharmmPsf

from .harmonic_restraint_force import HarmonicRestraintForce
from .harmonic_center_of_mass_restraint_force import HarmonicCenterOfMassRestraintForce
from .distance_restraint_force import DistanceRestraintForce
from .geometric_restraint_force import GeometricRestraintForce

from .cuda_integrator import CudaIntegrator
from .cuda_leap_frog_integrator import CudaLeapFrogIntegrator
from .cuda_langevin_piston_integrator import CudaLangevinPistonIntegrator
from .cuda_langevin_thermostat_integrator import CudaLangevinThermostatIntegrator
from .cuda_nose_hoover_integrator import CudaNoseHooverIntegrator
from .cuda_velocity_verlet_integrator import CudaVelocityVerletIntegrator

from .cuda_minimizer import CudaMinimizer
from .cuda_steepest_descent_minimizer import CudaSteepestDescentMinimizer
from .cuda_abnr_minimizer import CudaABNRMinimizer

from .subscriber import Subscriber
from .dcd_subscriber import DcdSubscriber
from .restart_subscriber import RestartSubscriber
from .dyna_subscriber import DynaSubscriber

from .timer import Timer
from .timer_profile import TimerProfile

__all__: list[str] = [
    # Utility
    "ApoCharmmError",
    "APO_STATUS_OK",
    "APO_STATUS_INVALID_ARGUMENT",
    "APO_STATUS_RUNTIME_ERROR",
    "APO_STATUS_CUDA_ERROR",
    "APO_STATUS_NOT_INITIALIZED",
    "APO_STATUS_NOT_IMPLEMENTED",
    # Enums
    "CrystalType",
    "DistanceRestraintCondition",
    "GeometricRestraintActivation",
    "GeometricRestraintSelectionMode",
    "MinimizationExitReason",
    "PeriodicBoundaryCondition",
    "VdwType",
    # Atom selection
    "AtomReference",
    "AtomSelection",
    "AtomSelector",
    # Manager objects
    "CharmmContext",
    "ForceManager",
    # Primary objects
    "CharmmCrd",
    "CharmmParameters",
    "CharmmPsf",
    # Forces and restraints
    "HarmonicRestraintForce",
    "HarmonicCenterOfMassRestraintForce",
    "DistanceRestraintForce",
    "GeometricRestraintForce",
    # Integrators
    "CudaIntegrator",
    "CudaLeapFrogIntegrator",
    "CudaLangevinPistonIntegrator",
    "CudaLangevinThermostatIntegrator",
    "CudaNoseHooverIntegrator",
    "CudaVelocityVerletIntegrator",
    # Minimizers
    "CudaMinimizer",
    "CudaSteepestDescentMinimizer",
    "CudaABNRMinimizer",
    # Subscribers
    "Subscriber",
    "DcdSubscriber",
    "RestartSubscriber",
    "DynaSubscriber",
    # Timing
    "Timer",
    "TimerProfile",
]
