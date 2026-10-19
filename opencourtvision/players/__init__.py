"""4-player identity tracking for doubles (no faces, no biometrics).

Pipeline: person detections (RF-DETR Nano, run by the Mac tool) -> court mask + in-play filter -> per-side 2x2
assignment with a cheap-first cue cascade (court side/team schedule, motion, colour, OSNet, learned head, serve
role + rotation) -> 4 stable ids. The user taps two players (ideally one per team); `deduce` fills in the rest.
See docs/player_id.md.
"""
from .deduce import deduce_ids  # noqa: F401
from .tracker import IDTracker  # noqa: F401
