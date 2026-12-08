"""NumPy inference for the categorical PPO vision-and-torque residual."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from vision_torque_residual import ACTION_MM, INPUTS, visual_signal

SCHEMA = 2
WIDTH = 32
INPUT_SCALE = (1., 4., 1.) * 3 + (1.,) * 12 + (.15,)


class PPOResidualPolicy:
    def __init__(self, document, digest):
        if (document["schema"] != SCHEMA or document["algorithm"] != "PPO"
                or tuple(document["inputs"]) != INPUTS or tuple(document["actions_mm"]) != ACTION_MM):
            raise ValueError("The checkpoint does not match the PPO residual interface.")
        self.digest = digest
        self.visual_pose_source = document["visual_pose_source"]
        if len(document["hidden"]) != 2:
            raise ValueError("Expected two PPO hidden layers.")
        self.hidden = (self.layer(document["hidden"][0], len(INPUTS), WIDTH),
                       self.layer(document["hidden"][1], WIDTH, WIDTH))
        self.actor = self.layer(document["actor"], WIDTH, len(ACTION_MM))
        self.critic = self.layer(document["critic"], WIDTH, 1)

    @staticmethod
    def layer(document, in_size, out_size):
        weight = np.asarray(document["weights"], dtype=np.float32)
        bias = np.asarray(document["bias"], dtype=np.float32)
        if (weight.shape != (in_size, out_size) or bias.shape != (out_size,)
                or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
            raise ValueError("Invalid PPO layer dimensions or values.")
        return weight, bias

    @classmethod
    def load(cls, path):
        content = Path(path).read_bytes()
        return cls(json.loads(content), sha256(content).hexdigest())

    @staticmethod
    def allows_action(features, *, continue_on_slip=False):
        if np.shape(features) != (len(INPUTS),) or not np.isfinite(features).all():
            return False
        if continue_on_slip:
            return True
        signal = visual_signal(features)
        return signal is not None and abs(signal[0]) < 2.

    def predict(self, features):
        value = np.clip(np.asarray(features, dtype=np.float32) / np.asarray(INPUT_SCALE, dtype=np.float32), -6., 6.)
        for weights, bias in self.hidden:
            value = np.tanh(value @ weights + bias)
        logits = np.asarray(value @ self.actor[0] + self.actor[1], dtype=np.float64)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        critic = (value @ self.critic[0] + self.critic[1])[..., 0]
        return log_probs, critic

    def decide(self, features, rng=None, *, continue_on_slip=False):
        if not self.allows_action(features, continue_on_slip=continue_on_slip):
            return 0, None
        log_probs, _ = self.predict(features)
        if rng is None:
            return int(log_probs.argmax()), None
        choice = int(rng.choice(len(ACTION_MM), p=np.exp(log_probs)))
        return choice, float(log_probs[choice])

    def action_mm(self, features):
        choice, _ = self.decide(features)
        return ACTION_MM[choice]
