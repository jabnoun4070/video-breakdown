"""Turn a finished result folder into a public example page, in its own folder of docs/.

    python tools/publish_result.py results/my-video --title "Interview" --note "Source, licence, model results"

Only use a video you may publish, and say where it comes from. The estimated age and gender of
the speakers are left out unless you add --keep-profile.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from video_breakdown import export, media  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--note", required=True, help="shown at the top of the page: source, licence, model results")
    parser.add_argument("--height", type=int, help="make the video this many pixels high, for example 480, to save space")
    parser.add_argument("--keep-profile", action="store_true")
    parser.add_argument("--home", nargs=2, metavar=("LINK", "TEXT"), help="a link at the top, for example ../ \"All examples\"")
    parser.add_argument("--poster", type=float, default=0, help="second at which the embedded version starts (index.html#stage)")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "docs/example")
    args = parser.parse_args()
    result = json.loads((args.result / "result.json").read_text(encoding="utf-8"))
    video = args.result / result["video"]["file"]
    if not args.height and video.stat().st_size > 95e6:
        raise SystemExit("GitHub refuses files over 100 MB. Add --height 480, or use a shorter video.")
    result.update(title=args.title, notes=[args.note], poster=args.poster)
    if args.home:
        result["home"] = {"url": args.home[0], "text": args.home[1]}
    if not args.keep_profile:
        result["people"] = {}
    out = args.output
    for old in [*out.glob("*.*"), out / "faces", out / "scenes", out / "subtitles"]:
        if old.name != "screenshot.png" and old.exists():
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    (out / "faces").mkdir(parents=True)
    if args.height:
        result["video"]["file"] = media.smaller_copy(video, out, args.height).name
        info = media.probe(out / result["video"]["file"])
        result["video"].update(width=info.width, height=info.height)
    else:
        shutil.copy(video, out)
    if (args.result / "scenes").is_dir():
        shutil.copytree(args.result / "scenes", out / "scenes")
    for person in result.get("faces_of", []):
        if person["cover"]:
            (out / "faces" / person["cover"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(args.result / "faces" / person["cover"], out / "faces" / person["cover"])
    for track in result["tracks"]:  # only the pictures the page shows; the rest would fill the repository
        if track["cover"]:
            target = out / "faces" / track["cover"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(args.result / "faces" / track["cover"], target)
        for point in track["points"]:
            point[6] = point[6] if point[6] == track["cover"] else ""
    export.write_all(out, result)
    (out / "timeline.html").rename(out / "index.html")
    (out / ".nojekyll").touch()
    print(f"Done: {out / 'index.html'}")


if __name__ == "__main__":
    main()
