"""Convert the official X2 URDF to USD using Isaac Lab's converter.

Preferred: use Isaac Lab's built-in tool directly (see README):
  isaaclab.bat -p scripts\\tools\\convert_urdf.py <urdf> <usd> --merge-joints --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none --headless

This wrapper exists so the paths live in one place. It shells out to
that tool; if the tool path/flags differ in your checkout, run it
with --help and adjust. The URDF must sit next to its meshes/ folder
(clone the official agibot_x2_urdf repo; do not move the URDF alone).
"""

import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", required=True,
                        help=r"e.g. C:\agibot_x2_urdf\X2_URDF-v1.4.0\X2-Ultra_simple_collision.urdf")
    parser.add_argument("--usd", default=None,
                        help="Output USD (default: <package>/assets/x2_ultra.usd)")
    parser.add_argument("--isaaclab", default=r"C:\IsaacLab")
    args = parser.parse_args()

    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    usd = args.usd or os.path.join(pkg, "assets", "x2_ultra.usd")
    os.makedirs(os.path.dirname(usd), exist_ok=True)
    tool = os.path.join(args.isaaclab, "scripts", "tools", "convert_urdf.py")
    bat = os.path.join(args.isaaclab, "isaaclab.bat")
    # Isaac Lab v2.3 URDF converter: --make-instanceable is NOT a URDF
    # flag (it belongs to the MJCF/mesh converters) and would fail with
    # "unrecognized arguments". Joint drives are disabled here because
    # robot_cfg.py defines the actuators.
    cmd = [bat, "-p", tool, args.urdf, usd,
           "--merge-joints", "--joint-stiffness", "0.0",
           "--joint-damping", "0.0", "--joint-target-type", "none",
           "--headless"]
    print("[INFO] Running:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=args.isaaclab)
    if result.returncode != 0:
        print("[ERROR] Conversion failed. Run the tool with --help and "
              "send back the output.")
        sys.exit(result.returncode)
    print(f"[INFO] Wrote {usd}")


if __name__ == "__main__":
    main()
