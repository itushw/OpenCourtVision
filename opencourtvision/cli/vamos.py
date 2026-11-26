"""`vamos analyze`: one match, an explicit region, features from opencourtvision.policy.

Region is whatever the caller passes. This command does not geolocate and does not upload the video.
"""
import argparse
import json
import sys

from ..policy import accept_manual_score, resolve


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="vamos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze", help="analyse one match under an explicit region")
    p.add_argument("video", nargs="?", help="match video. Omitted with --policy-only.")
    p.add_argument("--region", default=None, help="ISO 3166-1 alpha-2. No geolocation. Unknown values use the US feature set.")
    p.add_argument("--final", help='manual score, kept in every region, e.g. "6-4 6-3"')
    p.add_argument("--work", help="pipeline cache directory")
    p.add_argument("--policy-only", action="store_true", help="print the feature decision and do not read a video")
    return ap.parse_args(argv)


def decision_document(region, manual_score=None, config=None):
    """JSON-ready decision. Does not open a video and does not run a gated stage."""
    decision = resolve(region, config)
    return {
        "schema": "vamos.feature_policy.v1",
        "policy": decision.public(),
        "manual_score": accept_manual_score(manual_score),
    }


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd != "analyze":
        sys.exit(f"vamos: unknown command {args.cmd!r}")
    doc = decision_document(args.region, args.final)
    if not args.policy_only:
        if not args.video:
            sys.exit("vamos analyze: pass a video, or --policy-only")
        from ..pipeline import run

        class _Args:
            pass
        ns = _Args()
        ns.video = args.video
        ns.work = args.work
        ns.final = args.final
        ns.mode = "match" if args.final else "rallies"
        ns.reel_order = "length"
        ns.teams = ["Team A", "Team B"]
        ns.stt = False
        ns.model = None
        ns.render = None
        ns.name = "Match"
        ns.start = None
        ns.lead = 4.0
        ns.tail = 2.5
        ns.merge_gap = 1.0
        ns.story = False
        ns.hl = 12
        ns.hl_max = 240.0
        ns.segmenter = "smart"
        ns.region = args.region
        ns.motion = None
        doc["pipeline"] = {"feature_policy": run(ns).get("feature_policy")}
    json.dump(doc, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    main()
