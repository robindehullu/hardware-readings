"""hardware_readings.readings: what each reading returns, and what it raises or returns without the hardware."""
import pytest

from hardware_readings import readings


# ---------- nvidia-smi ----------

def test_the_gpu_readings(smi):
    assert readings.gpu_sample() == [[18400.0, 250.5, 61.0, 97.0, 1695.0]]
    assert readings.gpu_memory_used(5) == [18400]
    assert readings.gpu_memory_total() == 24576
    assert readings.gpu_compute_apps() == [("/home/u/bin/llama-server", 18000), ("/usr/bin/other", 300)]
    assert readings.gpu_processes() == (18400, [(1234, "C", "llama-server", 18000), (2345, "C+G", "firefox", 400)])
    assert readings.gpu_status()[0]["name"] == "NVIDIA GeForce RTX 3090" and readings.gpu_status()[0]["fan"] == "43"
    assert readings.gpu_inventory() == [{"name": "NVIDIA GeForce RTX 3090", "driver": "575.57.08",
                                         "vram": "24576 MiB", "power_limit": "370.00 W", "pcie_gen_max": "4",
                                         "pcie_width": "16", "vbios": "94.02"}]
    assert readings.cuda_driver_version() == "12.9"


def test_the_gpu_load_sample(smi):
    assert readings.gpu_load_sample() == dict(sm_mhz=1695.0, power_w=250.5, temp_c=61.5, util_pct=97.0,
                                              vram_mib=18400.0, encoder_pct=12.0, clock_event_reasons=0x4)


def test_a_load_sample_with_a_missing_column_raises(tmp_path, monkeypatch):
    import os

    from conftest import ANSWERS, fake_smi
    fake_smi(tmp_path / "bin", {**ANSWERS, "--query-gpu=clocks.sm,power.draw": "1695, 250.5, 0x4\n"})
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(ValueError):
        readings.gpu_load_sample()


def test_without_nvidia_smi(no_smi):
    with pytest.raises(FileNotFoundError):
        readings.gpu_sample()
    with pytest.raises(FileNotFoundError):
        readings.gpu_load_sample()
    assert readings.gpu_inventory() is None and readings.cuda_driver_version() is None


# ---------- /proc/meminfo ----------

def test_meminfo(meminfo):
    assert readings.meminfo_kib()["MemTotal"] == 65536000 and readings.meminfo_kib()["HugePages_Total"] == 0
    assert readings.meminfo_mib()["MemAvailable"] == 40000
    assert readings.ram_used_mib() == 24000


def test_without_meminfo_it_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(readings, "MEMINFO", tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        readings.ram_used_mib()


# ---------- /sys/class/hwmon ----------

def test_temperatures_follow_the_chip_names_given(hwmon):
    assert readings.temperatures("coretemp", "nvme", "jc42") == {"cpu": 61.0, "ssd": 52.0, "ram": 41.0}
    assert readings.temperatures("coretemp", "nvme", "acpitz")["ram"] == 99.0
    assert readings.cpu_package_temperature("coretemp") == 61.0
    assert readings.cpu_package_temperature("k10temp") is None


def test_without_sensors_the_temperatures_are_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(readings, "HWMON", tmp_path / "none")
    assert readings.temperatures("coretemp", "nvme", "jc42") == {"cpu": None, "ssd": None, "ram": None}


# ---------- /proc/stat, cpufreq ----------

def test_cpu_times_and_clock(cpu):
    cpu.tick((50, 100))
    t = readings.cpu_times()
    assert set(t) == {"cpu", "cpu0", "cpu1"}
    assert t["cpu0"] == (200, 150) and t["cpu1"] == (200, 100)   # totals since the fixture's first tick
    assert readings.cpu_mhz_max() == 4700


def test_without_cpufreq_the_clock_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(readings, "CPUFREQ", tmp_path / "none")
    with pytest.raises(FileNotFoundError):
        readings.cpu_mhz_max()
