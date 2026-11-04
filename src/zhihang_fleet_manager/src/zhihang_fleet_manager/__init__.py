"""Deterministic fleet coverage-planning primitives."""

from .adaptive_revisit import (  # noqa: F401
    RevisitConfig,
    RevisitPlan,
    RevisitTask,
    RevisitVehicle,
    SurveyCell,
    plan_active_revisits,
    revisit_priority,
)

from .coverage_planner import (  # noqa: F401
    CoverageParameters,
    CoverageMissionConstraints,
    FleetCoveragePlan,
    OptimizedFleetCoveragePlan,
    Point2D,
    RectangleBoundary,
    RoutePlan,
    VehicleTerminal,
    optimize_three_uav_coverage,
    partition_three_strips,
    plan_boustrophedon_route,
    plan_three_uav_coverage,
    resample_route,
    route_length,
)
from .fleet_coordinator import (  # noqa: F401
    FleetCoordinator,
    FleetSnapshot,
    TaskAssignment,
    UavAvailability,
    UavObservation,
)
