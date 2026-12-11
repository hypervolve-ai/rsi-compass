"""Validate explicit Docker GPU IDs without choosing devices for the caller."""

import re


def gpu_devices(value, counts):
    if value is None:
        return None
    devices = [part.strip() for part in value.split(",")]
    if (
        len(devices) not in counts
        or len(set(devices)) != len(devices)
        or any(
            not re.fullmatch(r"(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)", d) for d in devices
        )
    ):
        raise ValueError(f"--gpu-devices requires {sorted(counts)} distinct GPU IDs/UUIDs")
    return ",".join(devices)
