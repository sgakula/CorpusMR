"""On-demand GPU start (vcmr/api/gpu.py): fake EC2, no network."""
import time

import pytest

from vcmr.api import gpu
from vcmr.config import settings


class _EC2:
    def __init__(self, state, fail=False):
        self.state, self.fail, self.started = state, fail, 0

    def describe_instances(self, InstanceIds):
        return {"Reservations": [{"Instances": [{"State": {"Name": self.state}}]}]}

    def start_instances(self, InstanceIds):
        if self.fail:
            raise RuntimeError("InsufficientInstanceCapacity")
        self.started += 1


@pytest.fixture
def setup(monkeypatch, tmp_path):
    def make(state, fail=False):
        ec2 = _EC2(state, fail)
        monkeypatch.setattr(gpu, "_ec2", lambda: ec2)
        monkeypatch.setattr(gpu, "_started_at", 0.0)
        monkeypatch.setattr(gpu, "_last_attempt", 0.0)
        monkeypatch.setattr(gpu, "_health", (time.time(), False))
        monkeypatch.setattr(settings, "gpu_instance_id", "i-test")
        monkeypatch.setattr(settings, "llm_ledger_path", str(tmp_path / "llm_spend.jsonl"))
        return ec2
    return make


def test_starts_a_stopped_instance_once(setup):
    ec2 = setup("stopped")
    assert gpu.status() == "asleep"
    gpu._start()
    assert ec2.started == 1 and gpu.status() == "starting" and gpu.starts_last_day(time.time()) == 1


@pytest.mark.parametrize("state", ["running", "pending", "stopping"])
def test_leaves_other_states_alone(setup, state):
    ec2 = setup(state)
    gpu._start()
    assert ec2.started == 0


def test_daily_limit_and_failures_keep_the_cpu(setup, monkeypatch):
    ec2 = setup("stopped")
    monkeypatch.setattr(settings, "gpu_max_starts_per_day", 2)
    for _ in range(3):
        gpu._start()
    assert ec2.started == 2
    setup("stopped", fail=True)
    gpu._start()  # no capacity: no exception, still asleep
    assert gpu.status() == "asleep"


def test_wake_is_throttled_and_off_without_an_instance(setup, monkeypatch):
    setup("stopped")
    calls = []
    monkeypatch.setattr(gpu, "_start", lambda: calls.append(1))
    gpu.wake(); gpu.wake(); time.sleep(0.2)
    assert len(calls) == 1
    monkeypatch.setattr(settings, "gpu_instance_id", "")
    monkeypatch.setattr(gpu, "_last_attempt", 0.0)
    gpu.wake(); time.sleep(0.1)
    assert len(calls) == 1 and gpu.status() is None
