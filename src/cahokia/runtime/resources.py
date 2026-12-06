import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass

GIB = 1024**3


def command(*args):
    return subprocess.check_output(args, text=True, timeout=6).strip()


@dataclass(frozen=True)
class Resources:
    swap_used_mib: float
    memory_free_percent: int
    free_disk_gib: float
    battery_percent: int
    on_ac: bool
    cpu_speed_limit: int
    thermal_warning: bool

    @classmethod
    def read(cls, path):
        swap = command("sysctl", "-n", "vm.swapusage")
        pressure = command("memory_pressure", "-Q")
        power = command("pmset", "-g", "batt")
        thermal = command("pmset", "-g", "therm")
        swap_value = re.search(r"used\s*=\s*([0-9.]+)([KMG])", swap)
        free = re.search(r"free percentage:\s*(\d+)%", pressure)
        battery = re.search(r"(\d+)%;", power)
        if not (swap_value and free and battery):
            raise RuntimeError("could not parse macOS resource counters")
        speed = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", thermal)
        return cls(
            float(swap_value[1]) * {"K": 1 / 1024, "M": 1, "G": 1024}[swap_value[2]],
            int(free[1]), shutil.disk_usage(path).free / GIB, int(battery[1]), "AC Power" in power,
            int(speed[1]) if speed else 100,
            bool(re.search(r"Thermal_Level\s*=\s*[1-9]", thermal)),
        )


class ResourceGuard:
    def __init__(self, path, *, interval=10):
        self.path = path
        self.interval = interval
        self.baseline = None
        self.last = None
        self.last_at = float("-inf")
        self.strikes = 0

    def sample(self, memory_bytes=0):
        now = time.monotonic()
        if now - self.last_at < self.interval:
            return None, None
        current = Resources.read(self.path)
        if self.baseline is None:
            self.baseline = current
        self.last = current
        self.last_at = now
        immediate = (
            "low battery" if not current.on_ac and current.battery_percent <= 25 else
            "disk reserve" if current.free_disk_gib < 17 else
            "MLX active allocation over 11 GiB" if memory_bytes > 11 * GIB else None
        )
        sustained = (
            current.memory_free_percent < 15 or
            current.swap_used_mib - self.baseline.swap_used_mib > 1024 or
            current.cpu_speed_limit < 65 or current.thermal_warning
        )
        self.strikes = self.strikes + 1 if sustained else 0
        reason = immediate or ("sustained memory, swap, or thermal distress" if self.strikes >= 3 else None)
        return asdict(current), reason
