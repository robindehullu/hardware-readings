"""hardware_readings.sampler: the window summary, and that a sampler that died says so when it is stopped."""
import time

import pytest

from hardware_readings import sampler
from hardware_readings.sampler import NoSamples, Sampler


def wait_for(cond, cpu=None, seconds=5):
    """Wait until cond() holds, moving the CPU counters on between checks when given."""
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "timed out"
        if cpu:
            cpu.tick((10, 20))
        time.sleep(0.02)


def test_summary_of_two_samples(smi, cpu, hwmon):
    s = Sampler(cpu_chip="coretemp")
    first = s.sample()                       # utilization needs two readings: the first has none
    assert first["cpu_pct"] is None
    s.rows.append(first)
    cpu.tick((50, 100))
    s.rows.append(s.sample())
    assert s.rows[1]["cpu_pct"] == 75.0 and s.rows[1]["busiest_core_pct"] == 100.0
    m = s.summary()
    assert m == dict(samples=1, gpu_util=97.0, gpu_w=250.5, gpu_mhz=1695.0, gpu_temp_max=61.5, vram_max=18400.0,
                     vram_avg=18400.0, encoder=12.0, pct_power_capped=100.0, pct_thermal=0.0, cpu=75.0,
                     busiest_core=100.0, cpu_mhz=4700.0, cpu_temp_max=61.0)


def test_summary_is_cut_to_the_window(smi, cpu, hwmon):
    s = Sampler(cpu_chip="coretemp")
    s.sample()
    for t in (10.0, 11.0, 12.0):
        cpu.tick((50, 100))
        s.rows.append({**s.sample(), "t": t})
    assert s.summary(10.5, 12.0)["samples"] == 2
    with pytest.raises(NoSamples):
        s.summary(20, 30)


def test_the_thread_samples_and_stops(smi, cpu, hwmon):
    s = Sampler(cpu_chip="coretemp", every=0.01)
    s.start()
    wait_for(lambda: len(s.rows) >= 3, cpu)
    s.stop()
    assert not s.is_alive() and s.summary()["samples"] >= 2


def test_a_sampler_without_nvidia_smi_raises_on_stop(no_smi, cpu, hwmon):
    s = Sampler(cpu_chip="coretemp", every=0.01)
    s.start()
    s.join(5)
    assert not s.is_alive()
    with pytest.raises(FileNotFoundError):
        s.stop()


def test_a_garbled_reading_is_skipped_and_counted(smi, cpu, hwmon, monkeypatch):
    s = Sampler(cpu_chip="coretemp", every=0.01)
    calls = iter([ValueError("garbled")] + [None] * 1000)

    real = sampler.readings.gpu_load_sample

    def flaky(timeout):
        e = next(calls)
        if e:
            raise e
        return real(timeout)

    monkeypatch.setattr(sampler.readings, "gpu_load_sample", flaky)
    s.start()
    wait_for(lambda: len(s.rows) >= 2)
    s.stop()
    assert s.skipped == 1
