"""M1d — torque-speed target clipping, pure math on CPU (float64).

Per G1 actuator group (its real kp, kd, stall torque and no-load speed),
1e5 random (q, qd, q*):
- after clipping, the predicted PD torque kp (q* - q) - kd qd lies inside the
  envelope for 100% of samples;
- samples already inside are returned unchanged;
- the sample set is not vacuous: a sizeable share start outside the envelope.
"""

from __future__ import annotations

import pytest
import torch
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1

from joga.core.actions import clip_position_targets, torque_envelope

N = 100_000
TOL = 1e-9  # N*m, float64 round-off on torques up to 139 N*m
MIN_OUTSIDE = 0.2

GROUPS = {
    "5020": (g1.G1_ACTUATOR_5020, g1.ACTUATOR_5020),
    "7520_14": (g1.G1_ACTUATOR_7520_14, g1.ACTUATOR_7520_14),
    "7520_22": (g1.G1_ACTUATOR_7520_22, g1.ACTUATOR_7520_22),
    "4010": (g1.G1_ACTUATOR_4010, g1.ACTUATOR_4010),
    "waist": (g1.G1_ACTUATOR_WAIST, g1.ACTUATOR_5020),
    "ankle": (g1.G1_ACTUATOR_ANKLE, g1.ACTUATOR_5020),
}


@pytest.mark.parametrize("group", list(GROUPS))
def test_clip_keeps_torque_in_envelope(group):
    cfg, motor = GROUPS[group]
    kp, kd = torch.tensor(cfg.stiffness), torch.tensor(cfg.damping)
    tau_bar = torch.tensor(cfg.effort_limit)
    qd_bar = torch.tensor(motor.velocity_limit)
    g = torch.Generator().manual_seed(0)

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(N, generator=g, dtype=torch.float64)

    q = u(-2.0, 2.0)
    qd = u(-1.5, 1.5) * qd_bar  # includes |r| > 1
    # Targets whose unclipped torque spans +-2 tau_bar around the envelope.
    target = q + (u(-2.0, 2.0) * tau_bar + kd * qd) / kp

    def torque(t):
        return kp * (t - q) - kd * qd

    lo, hi = torque_envelope(qd, tau_bar, qd_bar)
    inside = (torque(target) >= lo) & (torque(target) <= hi)
    clipped = clip_position_targets(target, q, qd, kp, kd, tau_bar, qd_bar)
    tau = torque(clipped)

    assert (~inside).double().mean() >= MIN_OUTSIDE
    assert torch.all(tau <= hi + TOL) and torch.all(tau >= lo - TOL)
    assert torch.equal(clipped[inside], target[inside])


def test_envelope_shape():
    """Hand values: full torque at rest, fades with speed in the motion
    direction, braking side stays full, zero beyond no-load speed."""
    tau_bar, qd_bar = torch.tensor(10.0), torch.tensor(20.0)
    qd = torch.tensor([0.0, 10.0, 20.0, 30.0, -10.0, -30.0])
    lo, hi = torque_envelope(qd, tau_bar, qd_bar)
    assert hi.tolist() == [10.0, 5.0, 0.0, 0.0, 10.0, 10.0]
    assert lo.tolist() == [-10.0, -10.0, -10.0, -10.0, -5.0, 0.0]
