"""Device selection. No model is loaded here, so these stay in the fast suite."""

from __future__ import annotations

import pytest

from wiseowl.embeddings import _cuda_can_run, resolve_device


class FakeCuda:
    def __init__(self, capability, arch_list):
        self._capability = capability
        self._arch_list = arch_list

    def get_device_capability(self):
        if self._capability is None:
            raise RuntimeError("no device")
        return self._capability

    def get_arch_list(self):
        return self._arch_list


class FakeTorch:
    def __init__(self, capability, arch_list):
        self.cuda = FakeCuda(capability, arch_list)


SM_MODERN = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]


@pytest.mark.parametrize(
    ("capability", "arch_list", "expected"),
    [
        # A GTX 1060 (sm_61) against a build that dropped Pascal. The real case
        # on this project's development machine: is_available() says yes and the
        # first forward pass raises.
        ((6, 1), SM_MODERN, False),
        ((8, 6), SM_MODERN, True),
        ((8, 9), ["sm_86"], True),  # cubins run upward within a major version
        ((7, 5), ["sm_80"], False),  # different major
        ((8, 0), ["sm_86"], False),  # built for a higher minor than the device
        ((6, 1), [], False),
        (None, SM_MODERN, False),  # probing raises
    ],
)
def test_cuda_is_rejected_when_the_build_has_no_kernels(capability, arch_list, expected):
    assert _cuda_can_run(FakeTorch(capability, arch_list)) is expected


def test_explicit_device_is_never_second_guessed():
    """An explicit request must surface the driver's own error, not be rerouted."""
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("mps") == "mps"
