# main.py

"""
Unified entry point for the attachment-detection pipeline.

Location
========
This file lives at the project root, next to `data/` and `src/`. It puts
`src/` on `sys.path` before importing the pipeline modules, so all internal
imports (`from config import ...`, `from detect_attachments import ...`)
continue to work exactly as they do when each script is run directly.

WHY THIS FILE EXISTS
====================
The project is split into independent scripts under src/, each solving one
step of the dental attachment analysis:

    src/align.py                Rigid alignment of T1 onto T2 (interactive)
    src/detect_attachments.py   Locate attachments on each scan
    src/measure_volume.py       Integrate the volume of each attachment
    src/export_xlsx.py          Build the thesis Excel table

This file gives them a single, unified CLI. You never have to remember which
script goes first or which flags belong to which script. Internally it imports
the `run()` function exposed by each module and calls it in-process (no
subprocess), so a full run is fast and exceptions are easy to trace. Each
stage still works standalone via `python src/<script>.py ...` if needed.

DEPENDENCY ORDER
================
    align  ->  detect  ->  measure  ->  export

    align    Reads  data/<sample>/T1.stl and T2.stl.
             Writes data/processed/<sample>/T1_to_T2.npy and T1_aligned.stl.
             Interactive: opens a viewer, the user picks 4+ matching points
             with Shift+click on each scan, then presses Q or Enter.
             Because of this GUI, `pipeline` and `all` do NOT run align; the
             user must align each sample once before running them.

    detect   Reads T1.stl, T2.stl and (if present) T1_aligned.stl.
             Writes <scan>_segmented.ply, <scan>_attachment_labels.npy,
             <scan>_attachment_height.npy and <scan>_attachments.csv.
             Non-interactive when called with show="none" (the default in
             `pipeline`/`all`). With `detect --show seg` a viewer opens and
             blocks until you close it.

    measure  Reads the three files above for every scan that has them and
             writes volumes.csv with one row per attachment.

    export   Reads volumes.csv of every requested sample plus the optional
             manual_all.xlsx and writes results_all_samples.xlsx.

COMMANDS
========
    align      Align T1 to T2 for one sample.      (--check to reuse)
    detect     Run detection on one scan.          (--scan T1|T2|T1_aligned)
    measure    Measure volumes for one sample.
    export     Build the Excel from a list of samples.
    pipeline   Run detect -> measure -> export for a list of samples.
    all        Same as pipeline, but auto-discovers every sample under data/.

QUICK EXAMPLES
==============
    # Full run on every sample found in data/
    python main.py all

    # Full run on a subset
    python main.py pipeline --samples 1 2 4 5 6 8

    # Align one sample interactively (opens the picking GUI)
    python main.py align --sample 2

    # Re-verify a saved alignment without re-picking
    python main.py align --sample 2 --check

    # Re-run detection on T1 of sample 2 and open the viewer
    python main.py detect --sample 2 --scan T1 --show seg

    # Rebuild the Excel from a subset
    python main.py export --samples 1 2 3 4

    # Show options of any subcommand
    python main.py detect --help

PREREQUISITES
=============
- Python environment with numpy, open3d, scipy, scikit-learn, openpyxl.
- Every sample folder under data/ must contain T1.stl and T2.stl.
- Before running `pipeline` or `all`, each sample must already have been
  aligned at least once (run `python main.py align --sample N`). Otherwise
  detect(T1_aligned) has no input and that scan is skipped with a warning,
  but T1 and T2 detection still proceed and measure/export still run.

OUTPUT LAYOUT
=============
Everything non-raw is written under data/processed/<sample>/:

    T1_to_T2.npy                 (align)
    T1_aligned.stl               (align)
    <scan>_segmented.ply         (detect)
    <scan>_attachment_labels.npy (detect)
    <scan>_attachment_height.npy (detect)
    <scan>_attachments.csv       (detect)
    volumes.csv                  (measure)

and, once per run, data/processed/results_all_samples.xlsx (export).
"""

import argparse
import sys
from pathlib import Path

# Put src/ on the module search path so the pipeline modules can be imported
# by their bare names (config, align, ...) exactly as they are inside src/.
SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from align import load_transform, run as align_run
from config import PROCESSED_DIR
from detect_attachments import run as detect_run, SCANS, FOOT_WIDTH
from export_xlsx import run as export_run
from graphcut_cluster import run as graphcut_run
from measure_volume import run as measure_run
from run_all import discover_samples


# Returns the sample list from --samples or --all; exits if --all finds nothing.
def resolve_samples(args):
    if args.all:
        samples = discover_samples()
        if not samples:
            sys.exit("No sample folders found in data/")
        print(f"Discovered samples: {' '.join(samples)}")
        return samples
    return list(args.samples)


# Runs detect -> measure -> export for the given samples, in-process.
# A failure in one scan only skips that scan (a warning is printed), mirroring
# the original run_all.py behaviour of using check=False on subprocess calls.
def run_pipeline(samples, reverse=False, foot_width=FOOT_WIDTH, cluster=None):
    for s in samples:
        print(f"\n{'=' * 60}\n[sample {s}]\n{'=' * 60}")
        for scan in SCANS:
            # Remove any stale CSV so measure_volume cannot pick up old data
            # if this detection run fails.
            (PROCESSED_DIR / s / f"{scan}_attachments.csv").unlink(missing_ok=True)
            try:
                detect_run(s, scan, reverse=reverse, show="none",
                           foot_width=foot_width)
            except SystemExit as e:
                print(f"[!] {scan} skipped for sample {s}: {e}")
            if cluster == "graphcut":
                (PROCESSED_DIR / s / "graphcut" /
                 f"{scan}_attachments.csv").unlink(missing_ok=True)
                try:
                    graphcut_run(s, scan, show="none")
                except SystemExit as e:
                    print(f"[!] graphcut {scan} skipped for sample {s}: {e}")
        measure_run(s)
        if cluster == "graphcut":
            try:
                measure_run(s, source="graphcut")
            except SystemExit as e:
                print(f"[!] graphcut measure skipped for sample {s}: {e}")
    export_run(samples)
    if cluster == "graphcut":
        export_run(samples, source="graphcut")


# Aligns T1 to T2 for one sample; --check reuses the saved transform.
def cmd_align(args):
    if args.check:
        load_transform(args.sample)  # fail early instead of starting to pick
    align_run(args.sample, force=not args.check, show_mode=args.show)


# Runs attachment detection on one scan of one sample.
def cmd_detect(args):
    detect_run(args.sample, args.scan, reverse=args.reverse, show=args.show,
               foot_width=args.foot_width)


# Measures volumes for one sample.
def cmd_measure(args):
    measure_run(args.sample, source=args.source)


# Builds the Excel from a list of samples.
def cmd_export(args):
    samples = resolve_samples(args)
    export_run(samples, source=args.source)


# Full pipeline for a set of samples.
def cmd_pipeline(args):
    samples = resolve_samples(args)
    run_pipeline(samples, reverse=args.reverse, foot_width=args.foot_width,
                 cluster=args.cluster)


# Same pipeline, but auto-discovers every sample under data/.
def cmd_all(args):
    samples = discover_samples()
    if not samples:
        sys.exit("No sample folders found in data/")
    print(f"Discovered samples: {' '.join(samples)}")
    run_pipeline(samples, reverse=args.reverse, foot_width=args.foot_width,
                 cluster=args.cluster)


# Builds the CLI: one subcommand per stage, plus pipeline and all.
def build_parser():
    ap = argparse.ArgumentParser(
        description="Unified entry point for the attachment-detection pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py all\n"
            "  python main.py pipeline --samples 1 2 4 5 6 8\n"
            "  python main.py align   --sample 2\n"
            "  python main.py align   --sample 2 --check\n"
            "  python main.py detect  --sample 2 --scan T1\n"
            "  python main.py export  --samples 1 2 3 4\n"
        ),
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # align
    p = sub.add_parser("align", help="Align T1 to T2 for one sample.")
    p.add_argument("--sample", required=True, help="Sample folder name, e.g. 2")
    p.add_argument("--check", action="store_true",
                   help="reuse the saved transform (no picking)")
    p.add_argument("--show", choices=["overlay", "heatmap", "none"],
                   default="overlay",
                   help="what to display after alignment")
    p.set_defaults(func=cmd_align)

    # detect
    p = sub.add_parser("detect", help="Detect attachments on one scan.")
    p.add_argument("--sample", required=True, help="Sample folder name, e.g. 2")
    p.add_argument("--scan", choices=SCANS, default="T1",
                   help="which scan to process")
    p.add_argument("--reverse", action="store_true",
                   help="number attachments from the other end of the arch")
    p.add_argument("--foot-width", type=float, default=FOOT_WIDTH,
                   help="the saved mask stays this close to the cleaned region (mm)")
    p.add_argument("--show", choices=["seg", "none"], default="seg",
                   help="what to display after detection")
    p.set_defaults(func=cmd_detect)

    # measure
    p = sub.add_parser("measure", help="Measure volumes for one sample.")
    p.add_argument("--sample", required=True, help="Sample folder name, e.g. 2")
    p.add_argument("--source", default=None,
                   help="read artifacts from data/processed/<sample>/<source>/")
    p.set_defaults(func=cmd_measure)

    # export
    p = sub.add_parser("export", help="Build the Excel from some samples.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--samples", nargs="+", help="Sample folder names")
    g.add_argument("--all", action="store_true",
                   help="auto-discover every sample under data/")
    p.add_argument("--source", default=None,
                   help="read volumes from data/processed/<sample>/<source>/")
    p.set_defaults(func=cmd_export)

    # pipeline
    p = sub.add_parser(
        "pipeline",
        help="Run detect -> measure -> export for some samples.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--samples", nargs="+", help="Sample folder names")
    g.add_argument("--all", action="store_true",
                   help="auto-discover every sample under data/")
    p.add_argument("--reverse", action="store_true",
                   help="number attachments from the other end of the arch")
    p.add_argument("--foot-width", type=float, default=FOOT_WIDTH,
                   help="the saved mask stays this close to the cleaned region (mm)")
    p.add_argument("--cluster", choices=["graphcut"], default=None,
                   help="also re-segment with the graph-cut stage into graphcut/")
    p.set_defaults(func=cmd_pipeline)

    # all
    p = sub.add_parser(
        "all", help="Full pipeline on every sample in data/.")
    p.add_argument("--reverse", action="store_true",
                   help="number attachments from the other end of the arch")
    p.add_argument("--foot-width", type=float, default=FOOT_WIDTH,
                   help="the saved mask stays this close to the cleaned region (mm)")
    p.add_argument("--cluster", choices=["graphcut"], default=None,
                   help="also re-segment with the graph-cut stage into graphcut/")
    p.set_defaults(func=cmd_all)

    return ap


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
    