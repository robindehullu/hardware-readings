# hardware-readings: instructions for agents

Read README.md first. This package is imported by other repos in `~/bench` (README, "Users"), and evalkit's queue may
be running on this machine.

- Every module that reads the hardware lives here; a user repo never calls `nvidia-smi` or reads `/proc` or hwmon
  itself.
- Keep each function's failure behaviour (what it raises, when it returns None): callers depend on it. Change it only
  together with every caller.
- No machine values here: chip names and paths of this desktop come from the caller.
- Until evalkit uses this package, `readings` keeps the behaviour of `evalkit/hw.py`; a fix to one goes into the other.
- Tests fake `nvidia-smi` and the kernel files; they never depend on the real GPU.
- Before you commit, run these tests and the tests of every user repo.
