"""
API routes for safe demonstration activity generators.
Enables controlled generation of normal or pre-encryption suspicious file patterns
strictly inside data/test_environment/ for evaluation and demonstration.
"""

from fastapi import APIRouter, Query
from backend.api.schemas import GenericResponse
from backend.services.system_manager import system_manager
from monitoring.demo_generator import (
    prepare_test_environment,
    reset_test_environment,
    simulate_normal_activity,
    simulate_suspicious_activity,
)

router = APIRouter(prefix="/api/demo", tags=["Safe Demonstration"])


@router.post("/simulate-normal", response_model=GenericResponse)
def run_normal_simulation():
    """
    Trigger safe normal user activity in the test environment:
    - Occasional file modification with natural pauses
    - Low event rate, standard extensions
    """
    target = system_manager.monitored_directory
    res = simulate_normal_activity(target)
    return GenericResponse(
        status=res["status"],
        message=res["message"],
        data={"actions": res["actions_performed"]}
    )


@router.post("/simulate-suspicious", response_model=GenericResponse)
def run_suspicious_simulation(intensity: int = Query(25, ge=10, le=60)):
    """
    Trigger safe pre-encryption ransomware burst pattern in test environment:
    - Rapid file modifications across directories in sub-second bursts
    - High-frequency renaming
    - Extension transitions (.locked, .crypto)
    
    STRICTLY NON-DESTRUCTIVE: Writes test text only. Does not encrypt.
    """
    target = system_manager.monitored_directory
    res = simulate_suspicious_activity(target, intensity=intensity)
    return GenericResponse(
        status=res["status"],
        message=res["message"],
        data={
            "modified_count": res.get("modified_count", 0),
            "renamed_count": res.get("renamed_count", 0),
            "actions": res.get("actions_performed", [])
        }
    )


@router.post("/reset-env", response_model=GenericResponse)
def run_env_reset():
    """Reset test environment to clean baseline sample files."""
    target = system_manager.monitored_directory
    res = reset_test_environment(target)
    return GenericResponse(
        status=res["status"],
        message=res["message"]
    )
