"""Change the running factory simulation (for demos and tests).

    python -m iot_anomaly.simulator.control status
    python -m iot_anomaly.simulator.control drift 6        # hall becomes 6 °C warmer
    python -m iot_anomaly.simulator.control drift 0        # back to normal
    python -m iot_anomaly.simulator.control stuck humidity # humidity sensor freezes
    python -m iot_anomaly.simulator.control stuck off
    python -m iot_anomaly.simulator.control inject overheating 3
    python -m iot_anomaly.simulator.control invalid 2
    python -m iot_anomaly.simulator.control rate 50
"""
from __future__ import annotations

import json
import sys

from ..generator import ANOMALY_TYPES
from .main import read_control, write_control


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    if not args or args[0] in {"-h", "--help"}:
        print(__doc__)
        return
    ctrl = read_control()
    cmd = args[0]
    if cmd == "drift":
        ctrl["env_shift"] = float(args[1])
    elif cmd == "stuck":
        ctrl["stuck"] = None if args[1] == "off" else args[1]
    elif cmd == "inject":
        if args[1] not in ANOMALY_TYPES:
            raise SystemExit(f"type must be one of {ANOMALY_TYPES}")
        ctrl["inject"], ctrl["inject_count"] = args[1], int(args[2]) if len(args) > 2 else 1
    elif cmd == "invalid":
        ctrl["invalid"] = int(args[1])
    elif cmd == "rate":
        ctrl["rate"] = float(args[1])
    elif cmd != "status":
        raise SystemExit(__doc__)
    if cmd != "status":
        write_control(ctrl)
    print(json.dumps(ctrl, indent=2))


if __name__ == "__main__":
    main()
