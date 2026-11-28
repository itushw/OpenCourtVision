"""Runtime feature policy for one-shot analysis.

The pipeline and the MatchReport builder both call `resolve` / `run_stage`. A feature that is off is not
executed: the stage callable is not invoked, and the report section is `{status: disabled}`.

Region is an explicit setting (`vamos analyze --region`, or the same flag on the match pipeline). This
module does not read an IP address, a locale service, or anything off the device.

Gentil EP 3 393 608 is not decided here. EU and Spain default line calls on. Hold them by passing a
`PolicyConfig` override; do not fork the resolver.

An explicit `US` uses the restrictive set. Any other region that is not Spain and not a current EU
member state uses that same set. A value that is not a two-letter code is recorded as unknown and uses
that set too.
"""
from dataclasses import dataclass, field

# ISO 3166-1 alpha-2 of the EU member states, Spain included. Not a network lookup.
EU_MEMBER_STATES = frozenset(
    "AT BE BG CY CZ DE DK EE ES FI FR GR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split()
)

# Counsel-gated product features. Manual score entry is not in this list.
GATED_FEATURES = ("line_calls", "automatic_scoring", "ball_speed")
# Never produced, in any region. An override cannot turn these on.
NEVER_ON = ("outputs_3d", "frame_push")
# Always allowed. An override cannot turn this off. It is not inferred scoring.
ALWAYS_ON = ("manual_score",)

DISABLED_SECTION = {"status": "disabled", "reason": "region_default_off"}


def _restrictive():
    return {
        "line_calls": False,
        "automatic_scoring": False,
        "ball_speed": False,
        "outputs_3d": False,
        "frame_push": False,
        "manual_score": True,
    }


def _permissive():
    table = _restrictive()
    table["line_calls"] = True
    table["automatic_scoring"] = True
    table["ball_speed"] = True
    return table


@dataclass(frozen=True)
class PolicyConfig:
    """The table the resolver reads. Overrides are data.

    `overrides` maps a region code, or `"*"` for every region, to `{feature: bool}`.
    A specific region wins over `"*"`. `outputs_3d` and `frame_push` stay off.
    `manual_score` stays on. Example, if counsel holds line calls under Gentil:

        PolicyConfig(overrides={"ES": {"line_calls": False}, "FR": {"line_calls": False}})
    """
    permissive_regions: frozenset = EU_MEMBER_STATES
    overrides: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """One resolved region. `fallback` means the restrictive set was used and the request was not `US`."""
    requested: str
    region: str
    unknown: bool
    fallback: bool
    enabled: dict
    overridden: tuple

    def allows(self, feature):
        return bool(self.enabled.get(feature, False))

    def public(self):
        return {
            "requested": self.requested,
            "region": self.region,
            "unknown": self.unknown,
            "fallback": self.fallback,
            "enabled": dict(self.enabled),
            "overridden": list(self.overridden),
        }


def _code(region):
    return ("" if region is None else str(region)).strip().upper()


def resolve(region, config=None):
    """Resolve `region` to a feature decision. `None`, `""`, and non-alpha-2 values are unknown."""
    cfg = config or PolicyConfig()
    requested = _code(region)
    well_formed = len(requested) == 2 and requested.isalpha()
    permissive = well_formed and requested in cfg.permissive_regions
    enabled = _permissive() if permissive else _restrictive()
    unknown = not well_formed
    fallback = not permissive and requested != "US"
    overridden = []
    layers = []
    if "*" in cfg.overrides:
        layers.append(cfg.overrides["*"])
    if requested in cfg.overrides:
        layers.append(cfg.overrides[requested])
    for layer in layers:
        for feature, value in layer.items():
            if feature not in enabled or feature in NEVER_ON or feature in ALWAYS_ON:
                continue
            enabled[feature] = bool(value)
            if feature not in overridden:
                overridden.append(feature)
    for feature in NEVER_ON:
        enabled[feature] = False
    for feature in ALWAYS_ON:
        enabled[feature] = True
    effective = requested if permissive or requested == "US" else "US"
    return Decision(requested, effective, unknown, fallback, enabled, tuple(overridden))


@dataclass(frozen=True)
class StageResult:
    feature: str
    invoked: bool
    section: dict


def disabled_section():
    return dict(DISABLED_SECTION)


def run_stage(decision, feature, fn):
    """Call `fn` only when `feature` is on. Otherwise return the disabled section and do not call `fn`."""
    if not decision.allows(feature):
        return StageResult(feature, False, disabled_section())
    return StageResult(feature, True, fn())


def apply_match_gates(decision, producers):
    """Run each producer through `run_stage`. Disabled producers are not called.

    `producers` is an ordered mapping of feature name to a zero-argument callable.
    """
    return {feature: run_stage(decision, feature, fn) for feature, fn in producers.items()}


def accept_manual_score(value):
    """A score the user typed. Allowed in every region. This is not inferred scoring."""
    return value


def produce_line_calls():
    """In/out stage entry. The pipeline calls this only when the policy allows it.

    There is no inferred call on this path yet: an enabled run returns an empty list, not a guess.
    """
    return {"status": "enabled", "calls": []}


def produce_ball_speed():
    """Speed stage entry. Called only when the policy allows it. No sample is invented."""
    return {"status": "enabled", "caps": {"serve_kmh": 260, "rally_kmh": 200}, "samples": []}


def produce_outputs_3d():
    """Not a supported stage. `run_stage` does not call this."""
    raise RuntimeError("3D outputs are not produced")


def produce_frame_push():
    """Not a supported stage. Frames are not sent to a second device. `run_stage` does not call this."""
    raise RuntimeError("frames are not sent to a second device")
