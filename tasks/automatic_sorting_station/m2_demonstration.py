"""Record encoder observations and applied commands on CUDA until verification."""

import numpy as np


def joint_sample(arm, axes, jaws, closed_gap, *, velocity_targets=False):
    import torch

    driven = axes + jaws
    measured = arm.get_joint_positions(joint_indices=driven, clone=False)[0]
    velocity = arm.get_joint_velocities(joint_indices=axes, clone=False)[0]
    action = arm.get_applied_actions(clone=False)
    targets = action.joint_positions[0, driven]
    width = measured[7] - measured[8] + closed_gap
    command_width = targets[6] + closed_gap
    commands = [targets[:6]]
    if velocity_targets:
        commands.append(action.joint_velocities[0, axes])
    commands.append(command_width.reshape(1))
    return torch.cat((measured[:6], velocity, width.reshape(1))), torch.cat(commands)


def save(path, samples, hz):
    import torch

    steps, phases, observations, actions = zip(*samples, strict=True)
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, simulation_s=np.asarray(steps) / hz, phase=phases,
                        observation=torch.stack(observations).cpu().numpy(),
                        action=torch.stack(actions).cpu().numpy())
    pending.replace(path)
