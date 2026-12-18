"""This machine's hardware: the only caller of nvidia-smi and the only reader of /proc/meminfo, /proc/stat,
/proc/cpuinfo, /sys/class/hwmon, the cpufreq files, /sys/class/power_supply and the ACPI platform profile, for every
repo that uses this package.

Each function keeps the failure behaviour its callers rely on, so a caller still decides what a missing nvidia-smi or
an unreadable file means for it: nvidia-smi missing raises OSError (FileNotFoundError), one that hangs raises
subprocess.TimeoutExpired, output that cannot be read raises ValueError or IndexError. The functions that return None
say so.

The functions up to `temperatures` started as evalkit's `evalkit/hw.py` and keep its behaviour; the one difference is
that `temperatures` takes the hwmon chip names as arguments, because each repo keeps them in its own site.toml.
"""
import re
import subprocess
from pathlib import Path

HWMON = Path("/sys/class/hwmon")
MEMINFO = Path("/proc/meminfo")
PROC_STAT = Path("/proc/stat")
CPUFREQ = Path("/sys/devices/system/cpu")
CPUINFO = Path("/proc/cpuinfo")
POWER_SUPPLY = Path("/sys/class/power_supply")
PLATFORM_PROFILE = Path("/sys/firmware/acpi/platform_profile")
AC_TYPES = ("Mains", "USB")     # a supply of either type that is online powers the machine from a wall


# ---------- the GPU (nvidia-smi) ----------

def _smi(*args, timeout) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout).stdout


def _query(fields: str, timeout, units=True) -> str:
    return _smi(f"--query-gpu={fields}", "--format=csv,noheader" + (",nounits" if units else ""), timeout=timeout)


def gpu_sample(timeout=5) -> list[list[float]]:
    """Per GPU: memory used (MiB), power draw (W), temperature (°C), utilization (%), SM clock (MHz)."""
    out = _query("memory.used,power.draw,temperature.gpu,utilization.gpu,clocks.sm", timeout)
    return [[float(x) for x in line.split(",")] for line in out.strip().splitlines()]


def gpu_load_sample(timeout=5) -> dict:
    """The first GPU's load as a game sees it: sm_mhz, power_w, temp_c, util_pct, vram_mib, encoder_pct (the video
    encoder a stream uses), and clock_event_reasons, nvidia-smi's bit mask of why the clock is held down (0x4 power
    cap, 0x20 and 0x40 thermal)."""
    line = _query("clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used,utilization.encoder,"
                  "clocks_event_reasons.active", timeout).strip().splitlines()[0]
    *nums, reasons = [x.strip() for x in line.split(",")]
    keys = ("sm_mhz", "power_w", "temp_c", "util_pct", "vram_mib", "encoder_pct")
    if len(nums) != len(keys):
        raise ValueError(f"nvidia-smi printed {line!r}")
    return dict(zip(keys, map(float, nums)), clock_event_reasons=int(reasons, 16))


def gpu_memory_used(timeout) -> list[int]:
    """Per GPU: memory used, MiB."""
    return [int(float(x)) for x in _query("memory.used", timeout).split()]


def gpu_memory_total(timeout=30) -> int:
    """The first GPU's memory, MiB."""
    return int(_query("memory.total", timeout).split()[0])


def gpu_compute_apps(timeout=30) -> list[tuple[str, int]]:
    """(process name, MiB) of every compute process on the GPUs."""
    out = _smi("--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits", timeout=timeout)
    apps = []
    for line in out.splitlines():
        if "," not in line:
            continue
        name, mib = line.rsplit(",", 1)
        apps.append((name, int(mib)))
    return apps


def gpu_processes(timeout=15) -> tuple[int, list[tuple[int, str, str, int]]]:
    """(the first GPU's memory used in MiB, [(pid, type, process name, MiB)] from nvidia-smi's process table, graphics
    processes included). The process name is the executable's file name."""
    total = gpu_memory_used(timeout)[0]
    table = _smi(timeout=timeout)
    procs = [(int(pid), typ, name.rsplit("/", 1)[-1], int(mib)) for pid, typ, name, mib in
             re.findall(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+(.+?)\s+(\d+)MiB\s*\|", table)]
    return total, procs


def gpu_status(timeout=5) -> list[dict]:
    """Per GPU the readings a dashboard shows, as text: name, util, mem_used, mem_total, power, power_limit, temp,
    clock, fan."""
    keys = ["name", "util", "mem_used", "mem_total", "power", "power_limit", "temp", "clock", "fan"]
    out = _query("name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm,"
                 "fan.speed", timeout).strip().splitlines()
    return [dict(zip(keys, [x.strip() for x in line.split(",")])) for line in out]


def gpu_inventory(timeout=20) -> list[dict] | None:
    """Per GPU what identifies the card, with units as nvidia-smi prints them (name, driver, vram, power_limit,
    pcie_gen_max, pcie_width, vbios); None when nvidia-smi is not installed or prints nothing."""
    try:
        out = _query("name,driver_version,memory.total,power.limit,pcie.link.gen.max,pcie.link.width.current,"
                     "vbios_version", timeout, units=False).strip()
    except OSError:
        return None
    if not out:
        return None
    return [dict(zip(["name", "driver", "vram", "power_limit", "pcie_gen_max", "pcie_width", "vbios"],
                     [x.strip() for x in line.split(",")])) for line in out.splitlines()]


def cuda_driver_version(timeout=20) -> str | None:
    """The CUDA version in nvidia-smi's banner; None when it is not installed or the banner has none."""
    try:
        banner = _smi(timeout=timeout).strip()
    except OSError:
        return None
    m = re.search(r"CUDA Version:\s*([\d.]+)", banner)
    return m.group(1) if m else None


# ---------- memory (/proc/meminfo) ----------

def meminfo_kib() -> dict[str, int]:
    """Every /proc/meminfo field in kB, as the kernel reports it."""
    with open(MEMINFO) as f:
        return {line.split(":")[0]: int(line.split()[1]) for line in f}


def meminfo_mib() -> dict[str, int]:
    return {k: v // 1024 for k, v in meminfo_kib().items()}


def ram_used_mib() -> int:
    """RAM in use, MiB: MemTotal - MemAvailable."""
    m = meminfo_kib()
    return (m["MemTotal"] - m["MemAvailable"]) // 1024


# ---------- temperatures (/sys/class/hwmon) ----------

def _chips() -> list[tuple[str, dict[str, float]]]:
    """(chip name, {sensor label: °C}) for every hwmon chip that can be read. A sensor without a label is named by
    its file (temp1_input)."""
    out = []
    for h in sorted(HWMON.glob("hwmon*")):
        try:
            name = (h / "name").read_text().strip()
            vals = {}
            for t in h.glob("temp*_input"):
                lab = t.with_name(t.name.replace("_input", "_label"))
                vals[lab.read_text().strip() if lab.exists() else t.name] = int(t.read_text()) / 1000
        except OSError:
            continue
        out.append((name, vals))
    return out


def temperatures(cpu_chip: str, ssd_chip: str, ram_chip: str) -> dict:
    """{cpu, ssd, ram}: the CPU package, the hottest sensor of the SSD chips and the hottest of the RAM chips, °C (None
    when there is no such sensor). The chip names come from the caller's site.toml."""
    out = {"cpu": None, "ssd": None, "ram": None}
    for name, vals in _chips():
        if name == cpu_chip:
            out["cpu"] = vals.get("Package id 0", max(vals.values(), default=None))
        elif name == ssd_chip and vals:
            out["ssd"] = max(out["ssd"] or 0, *vals.values())
        elif name == ram_chip and vals:
            out["ram"] = max(out["ram"] or 0, *vals.values())
    return out


def cpu_package_temperature(cpu_chip: str) -> float | None:
    """The CPU package temperature, °C, as `temperatures` reads it; None when the chip is not there."""
    return next((vals.get("Package id 0", max(vals.values(), default=None))
                 for name, vals in _chips() if name == cpu_chip), None)


# ---------- the CPU (/proc/stat, cpufreq) ----------

def cpu_times() -> dict[str, tuple[int, int]]:
    """Per line of /proc/stat that starts with `cpu` ("cpu" for the whole CPU, "cpu0", "cpu1", ...): (total jiffies,
    idle jiffies, iowait included). Utilization is the change between two readings."""
    out = {}
    with open(PROC_STAT) as f:
        for line in f:
            if line.startswith("cpu"):
                p = line.split()
                v = [int(x) for x in p[1:9]]
                out[p[0]] = (sum(v), v[3] + v[4])
    return out


def cpu_mhz_max() -> int:
    """The highest current clock over all cores, MHz (cpufreq's scaling_cur_freq)."""
    files = list(CPUFREQ.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"))
    if not files:
        raise FileNotFoundError(f"no scaling_cur_freq under {CPUFREQ}")
    return max(int(f.read_text()) for f in files) // 1000


def cpu_model() -> str | None:
    """The CPU's model name (/proc/cpuinfo's first `model name`); None when the file has none."""
    with open(CPUINFO) as f:
        for line in f:
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return None


# ---------- power (/sys/class/power_supply, the ACPI platform profile): what a laptop adds ----------

def _read(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def power_state() -> dict | None:
    """{ac_online, batteries: [{name, capacity_pct, status}]} of the machine's own supplies; None when it has neither
    a wall supply nor a battery (a desktop). A battery of a device (a mouse: scope Device) is left out. ac_online is
    True when a Mains or USB supply is online, None when the machine has a battery but no supply that says."""
    if not POWER_SUPPLY.is_dir():
        return None
    ac, batteries = [], []
    for d in sorted(POWER_SUPPLY.iterdir()):
        kind = _read(d / "type")
        if kind in AC_TYPES and _read(d / "online") is not None:
            ac.append(_read(d / "online") == "1")
        elif kind == "Battery" and _read(d / "scope") != "Device":
            capacity = _read(d / "capacity")
            batteries.append({"name": d.name, "capacity_pct": int(capacity) if capacity is not None else None,
                              "status": _read(d / "status")})
    if not ac and not batteries:
        return None
    return {"ac_online": any(ac) if ac else None, "batteries": batteries}


def platform_profile() -> str | None:
    """The ACPI platform profile (low-power, balanced, performance, ...); None when the firmware has none."""
    return _read(PLATFORM_PROFILE)
