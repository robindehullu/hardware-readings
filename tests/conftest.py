"""Fakes for the hardware: an nvidia-smi script first on PATH that prints canned output, and temporary kernel files."""
import os
import stat
from pathlib import Path

import pytest

from hardware_readings import readings

TABLE = """\
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 575.57.08              Driver Version: 575.57.08      CUDA Version: 12.9     |
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|=========================================================================================|
|    0   N/A  N/A            1234      C   /home/u/src/llama-serve/build/bin/llama-server  18000MiB |
|    0   N/A  N/A            2345    C+G   /usr/lib/firefox/firefox                         400MiB |
+-----------------------------------------------------------------------------------------+
"""
ANSWERS = {   # the part of the command line that tells the queries apart -> what nvidia-smi prints (longest first)
    "--query-gpu=clocks.sm,power.draw": "1695, 250.5, 61.5, 97, 18400, 12, 0x0000000000000004\n",
    "--query-gpu=memory.used,power.draw": "18400, 250.5, 61, 97, 1695\n",
    "--query-gpu=memory.used": "18400\n",
    "--query-gpu=memory.total": "24576\n",
    "--query-compute-apps": "/home/u/bin/llama-server, 18000\n/usr/bin/other, 300\nno comma here\n",
    "--query-gpu=name,utilization": "NVIDIA GeForce RTX 3090, 97, 18400, 24576, 250.5, 370.0, 61, 1695, 43\n",
    "--query-gpu=name,driver_version": "NVIDIA GeForce RTX 3090, 575.57.08, 24576 MiB, 370.00 W, 4, 16, 94.02\n",
}


def fake_smi(bin_dir: Path, answers: dict):
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "nvidia-smi"
    cases = "".join(f"  *'{k}'*) cat <<'EOT'\n{v}EOT\n;;\n" for k, v in answers.items())
    script.write_text(f"#!/bin/sh\ncase \"$*\" in\n{cases}  '') cat <<'EOT'\n{TABLE}EOT\n;;\nesac\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def smi(tmp_path, monkeypatch):
    fake_smi(tmp_path / "bin", ANSWERS)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture
def no_smi(tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))


@pytest.fixture
def meminfo(tmp_path, monkeypatch):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       65536000 kB\nMemFree:         1024000 kB\nMemAvailable:   40960000 kB\n"
                 "Active(anon):      123 kB\nHugePages_Total:       0\nSwapTotal:       2097152 kB\nSwapFree:        2097152 kB\n")
    monkeypatch.setattr(readings, "MEMINFO", f)
    return f


def chip(root: Path, n: int, name: str, sensors: dict):
    d = root / f"hwmon{n}"
    d.mkdir(parents=True)
    (d / "name").write_text(name + "\n")
    for i, (label, millidegrees) in enumerate(sensors.items(), 1):
        (d / f"temp{i}_input").write_text(f"{millidegrees}\n")
        if label:
            (d / f"temp{i}_label").write_text(label + "\n")


@pytest.fixture
def hwmon(tmp_path, monkeypatch):
    root = tmp_path / "hwmon"
    chip(root, 0, "coretemp", {"Package id 0": 61000, "Core 0": 55000})
    chip(root, 1, "nvme", {"Composite": 40000})
    chip(root, 2, "nvme", {"Composite": 47500, "Sensor 1": 52000})
    chip(root, 3, "jc42", {None: 38000})
    chip(root, 4, "jc42", {None: 41000})
    chip(root, 5, "acpitz", {None: 99000})
    monkeypatch.setattr(readings, "HWMON", root)
    return root


@pytest.fixture
def cpu(tmp_path, monkeypatch):
    """/proc/stat and cpufreq for two cores; `cpu.tick(busy)` adds 100 jiffies per core, `busy` of them not idle."""
    stat_file, freq = tmp_path / "stat", tmp_path / "cpufreq"
    for i, khz in enumerate((4_700_000, 800_000)):
        d = freq / f"cpu{i}" / "cpufreq"
        d.mkdir(parents=True)
        (d / "scaling_cur_freq").write_text(f"{khz}\n")
    monkeypatch.setattr(readings, "PROC_STAT", stat_file)
    monkeypatch.setattr(readings, "CPUFREQ", freq)

    class Cpu:
        busy = idle = 0

        def tick(self, busy: tuple[int, int]):
            self.busy, self.idle = (self.busy + sum(busy), self.idle + sum(100 - b for b in busy))
            self.cores = getattr(self, "cores", [[0, 0], [0, 0]])
            for c, b in zip(self.cores, busy):
                c[0] += b
                c[1] += 100 - b
            lines = [f"cpu  {self.busy} 0 0 {self.idle} 0 0 0 0 0 0"]
            lines += [f"cpu{i} {u} 0 0 {d} 0 0 0 0 0 0" for i, (u, d) in enumerate(self.cores)]
            stat_file.write_text("\n".join(lines) + "\nintr 1 2 3\n")

    c = Cpu()
    c.tick((0, 0))
    return c
