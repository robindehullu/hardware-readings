"""A sampler that reads the GPU and the CPU once a second in a thread, and sums up any window of it afterwards
(started from `~/bench/bin/benchlib.py`). It reads only through `readings`.

    s = Sampler(cpu_chip="coretemp")
    s.start()
    ... play ...
    s.stop()                       # raises what stopped the thread, if anything did
    s.summary(t0, t1)              # the seconds of the measured window (time.time())

A reading nvidia-smi garbles (ValueError, IndexError) is skipped and counted in `skipped`; anything else that goes
wrong in the thread (nvidia-smi missing, a hang, a bug) stops it, and `stop()` raises it, so a pass never gets a
summary built from a sampler that quietly died.
"""
import subprocess
import threading
import time
from statistics import mean

from . import readings

POWER_CAP = 0x4                 # nvidia-smi clocks_event_reasons: software power cap
THERMAL = 0x20 | 0x40           # software and hardware thermal slowdown


class NoSamples(ValueError):
    """The window holds no sample with a CPU reading (the first sample has none: utilization needs two)."""


class Sampler(threading.Thread):
    def __init__(self, cpu_chip: str, every: float = 1.0, timeout: float = 5):
        super().__init__(daemon=True)
        self.cpu_chip, self.every, self.timeout = cpu_chip, every, timeout
        self.rows: list[dict] = []
        self.skipped = 0
        self.error: BaseException | None = None
        self._stop_event = threading.Event()
        self._prev = None

    def _cpu(self) -> tuple[float | None, float | None]:
        """(whole CPU %, busiest logical core %) since the last call: a busiest core near 100% while the GPU is below
        95% means the CPU holds the frame rate."""
        cur = readings.cpu_times()
        prev, self._prev = self._prev, cur
        if prev is None:
            return None, None
        util = {k: 100 * (1 - (cur[k][1] - prev[k][1]) / max(1, cur[k][0] - prev[k][0])) for k in cur if k in prev}
        whole = util.pop("cpu")
        return round(whole, 1), round(max(util.values()), 1)

    def sample(self) -> dict:
        row = {"t": time.time(), **readings.gpu_load_sample(self.timeout)}
        row["cpu_pct"], row["busiest_core_pct"] = self._cpu()
        row["cpu_mhz"] = readings.cpu_mhz_max()
        row["cpu_temp_c"] = readings.cpu_package_temperature(self.cpu_chip)
        return row

    def run(self):
        try:
            while not self._stop_event.is_set():
                t = time.monotonic()
                try:
                    self.rows.append(self.sample())
                except (ValueError, IndexError):
                    self.skipped += 1
                self._stop_event.wait(max(0.0, self.every - (time.monotonic() - t)))
        except (OSError, subprocess.TimeoutExpired) as e:
            self.error = e
        except BaseException as e:      # a bug: keep it for stop() to raise, with its traceback
            self.error = e
            raise

    def stop(self):
        self._stop_event.set()
        self.join(self.timeout + 5)
        if self.error is not None:
            raise self.error

    def summary(self, t0: float = 0, t1: float = float("inf")) -> dict:
        r = [x for x in self.rows if t0 <= x["t"] <= t1 and x["cpu_pct"] is not None]
        if not r:
            raise NoSamples(f"no sample between {t0} and {t1} ({len(self.rows)} in all, {self.skipped} skipped)")

        def avg(k):
            return round(mean(x[k] for x in r), 1)

        def share(mask):
            return round(100 * mean(bool(x["clock_event_reasons"] & mask) for x in r), 1)

        temps = [x["cpu_temp_c"] for x in r if x["cpu_temp_c"] is not None]
        return dict(samples=len(r), gpu_util=avg("util_pct"), gpu_w=avg("power_w"), gpu_mhz=avg("sm_mhz"),
                    gpu_temp_max=max(x["temp_c"] for x in r), vram_max=max(x["vram_mib"] for x in r),
                    vram_avg=avg("vram_mib"), encoder=avg("encoder_pct"), pct_power_capped=share(POWER_CAP),
                    pct_thermal=share(THERMAL), cpu=avg("cpu_pct"), busiest_core=avg("busiest_core_pct"),
                    cpu_mhz=avg("cpu_mhz"), cpu_temp_max=max(temps, default=None))
