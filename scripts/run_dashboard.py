#!/usr/bin/env python3
"""Dashboard launcher for Entrova AI monitoring interface."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    """Launch Streamlit dashboard."""
    parser = argparse.ArgumentParser(
        description="Entrova AI - Monitoring Dashboard",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port to run Streamlit on (default: 8501)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="artifacts",
        help="Path to artifacts directory (default: artifacts)",
    )

    args = parser.parse_args()

    # Get project root and dashboard path
    project_root = Path(__file__).resolve().parent.parent
    dashboard_file = project_root / "apps" / "dashboard.py"

    if not dashboard_file.exists():
        print(f"Error: Dashboard file not found at {dashboard_file}", file=sys.stderr)
        return 1

    # Configure Streamlit command
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_file),
        f"--logger.level=info",
        f"--server.port={args.port}",
    ]

    print("=" * 80)
    print("Entrova AI - Monitoring Dashboard")
    print("=" * 80)
    print(f"Dashboard: {dashboard_file}")
    print(f"Artifacts Dir: {args.artifacts_dir}")
    print(f"URL: http://localhost:{args.port}")
    print("=" * 80)
    print("Starting Streamlit server...")
    print("Press Ctrl+C to stop\n")

    try:
        result = subprocess.run(command, check=False)
        return result.returncode
    except KeyboardInterrupt:
        print("\n\nDashboard stopped.")
        return 0
    except Exception as e:
        print(f"Error launching dashboard: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
