"""Protocol-aligned multi-turn Search-R1 inference package."""

from inference.protocol import (
    ACTION_RE,
    INVALID_ACTION_MSG,
    StopOnMarkerOrEos,
    build_observation,
    format_documents,
    parse_action,
    truncate_response,
)

__all__ = [
    "ACTION_RE",
    "INVALID_ACTION_MSG",
    "StopOnMarkerOrEos",
    "build_observation",
    "format_documents",
    "parse_action",
    "truncate_response",
]
