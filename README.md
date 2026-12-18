# hardware-readings

This desktop's hardware readings in one package, for every benchmark repo in `~/bench` that measures on it:

- `hardware_readings.readings`: the only caller of `nvidia-smi` and the only reader of `/proc/meminfo`, `/proc/stat`,
  `/proc/cpuinfo`, `/sys/class/hwmon`, the cpufreq files, `/sys/class/power_supply` and the ACPI platform profile.
  Each function says what it raises or when it returns None, so the caller decides what a missing reading means for
  it.
- `hardware_readings.sampler.Sampler`: GPU and CPU once a second in a thread, summed up over any window afterwards
  (GPU load, power, clocks, VRAM, video encoder, power and thermal limits, CPU load and its busiest core).

Why one package: a readout that changes (a driver that prints another column) is then fixed once, not in every repo.

## Users

| Repo | How |
|---|---|
| gamekit (`~/bench/gamekit`) | path dependency in its `pyproject.toml` |
| evalkit (`~/bench/evalkit`) | not yet: its `evalkit/hw.py` is the original of `readings`; it moves here in a change of its own |

Machine-specific names (the hwmon chips) are not kept here: each repo passes them from its own `site.toml`.

## Commands

```bash
uv sync
.venv/bin/python -m pytest -q tests
```

A change here reaches every user on its next `uv sync`. Run the users' tests too before you commit one.
