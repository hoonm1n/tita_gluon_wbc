"""DESKTOP_DRY_RUN. Verify the matched command stream and plateau admission."""
from types import SimpleNamespace

import torch

from train_progressive_posture import PairedPose, indexed_uniform


def test_indexing_is_invariant_to_reset_batch_and_does_not_touch_rng():
    ids = torch.arange(4096)
    counters = 1 + ids % 13
    before = torch.random.get_rng_state()
    all_worlds = indexed_uniform(ids, counters, 42, 2, 0)
    subset = indexed_uniform(ids[::3], counters[::3], 42, 2, 0)
    torch.testing.assert_close(all_worlds[::3], subset, atol=0, rtol=0)
    assert ((all_worlds >= 0) & (all_worlds < 1)).all()
    assert torch.equal(before, torch.random.get_rng_state())


def test_plateau_admission_uses_actual_ramp_and_remaining_time():
    pose = object.__new__(PairedPose)
    pose.cfg = SimpleNamespace(roll_range=(0.,0.), pitch_range=(0.,0.), height_range=(.42,.42),
                               rel_nominal_envs=0., plateau=True, joint_bonus=False)
    pose._nominal = torch.tensor([0.,0.,.335])
    pose._rates = torch.tensor([.15,.15,.02])
    pose.target = torch.tensor([[0.,0.,.27],[0.,0.,.27],[0.,0.,.335]])
    pose._command = pose.target.clone()
    pose._env = SimpleNamespace(step_dt=.02,max_episode_length=1000,
                                episode_length_buf=torch.tensor([470, 500, 999]))
    pose.time_left = torch.full((3,),10.)
    pose.command_counter = torch.tensor([1,1,0])
    pose.hold_age = torch.tensor([5.,4.,0.])
    pose.accepted = torch.zeros(3,dtype=torch.long)
    pose.skipped = torch.zeros_like(pose.accepted)
    pose.uniform = lambda ids, field, bounds=(0.,1.): torch.full((len(ids),),bounds[0]+.5*(bounds[1]-bounds[0]))
    pose._resample_command(torch.arange(3))
    torch.testing.assert_close(pose.target[:,2],torch.tensor([.42,.27,.42]))
    assert pose.time_left[0] >= 10.5 and pose.time_left[1] > 10.
    assert pose.hold_age[1] == 4. and pose.hold_age[0] == 0.
    assert pose.skipped.tolist()==[0,1,0]


def test_joint_bonus_cannot_increase_when_only_speed_error_increases():
    from train_progressive_posture import joint_success

    vel = torch.tensor([[0.,0.,0.],[.04,0.,0.],[.11,0.,0.],[.11,0.,0.]])
    h = torch.tensor([.01,.01,.01,.01])
    age = torch.tensor([3.,3.,3.,.5])
    ramp = torch.ones(4)
    result = joint_success(vel,h,age,ramp)
    assert (result[:3].diff()<0).all()
    assert result[-1] == 0
