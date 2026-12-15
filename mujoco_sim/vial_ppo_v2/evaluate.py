"""Open development probes with a frozen checkpoint, no optimizer steps."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch

from .environment import Pick
from .learn import PPO
from .starts import Case
from .train import cases, evaluate, DIAG


class NoXY(Pick):
    """Remove only the initial visual alignment feature for a paired diagnostic."""
    def commands(self):
        cmd = super().commands()
        cmd[:,4:6] = 0
        return cmd


def bank(name):
    if name == "unseen":
        return [Case(src,x,y,2.) for src in ("BG7","BJ5") for x,y in DIAG]
    if name == "higher":
        return [Case(c.src,c.dx,c.dy,4.) for c in cases("risk")]
    return cases(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--bank",choices=["mixed","early","risk","unseen","higher"],required=True)
    p.add_argument("--tips",required=True,choices=["slim"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--no-xy",action="store_true")
    args = p.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    agent, update = PPO.load(args.checkpoint)
    if args.no_xy and not agent.cfg.align:
        p.error("The ablation needs a checkpoint with RGB alignment features")
    starts = bank(args.bank)
    kind = NoXY if args.no_xy else Pick
    env = kind(len(starts),args.tips,starts,"stationary",align=agent.cfg.align)
    try:
        spec = dict(args=vars(args),env=env.spec,ppo=asdict(agent.cfg),update=update)
        (args.out/"config.json").write_text(json.dumps(spec,default=str,indent=2))
        evaluate(env,agent,args.out/"after")
    finally:
        env.close()
