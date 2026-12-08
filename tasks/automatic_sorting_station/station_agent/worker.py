"""Isolated PhyAgentOS process for a single simulation run."""

import asyncio
from importlib.metadata import version
import json
import sys

from .runtime import StationRun


async def serve():
    if version("PhyAgentOS-ai") != "1.2.0":
        raise RuntimeError("Install the version in station_agent/requirements.txt.")
    run = None
    finished = False
    while line := await asyncio.to_thread(sys.stdin.readline):
        try:
            message = json.loads(line)
            op, args = message["op"], message["args"]
            if op == "open" and run is None:
                run = StationRun(args)
                result = {"task_id": run.task.task_id, "memory": str(run.memory.store.path)}
            elif op == "prepare":
                result = await run.prepare(**args)
            elif op == "admit":
                result = await run.admit(**args)
            elif op == "result":
                result = run.result(**args)
            elif op == "finish":
                result = await run.finish(**args)
                finished = True
            else:
                raise ValueError("Unknown station operation or duplicate open.")
            answer = {"result": result}
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(answer, allow_nan=False), flush=True)
        if finished:
            return
    if run is not None:
        await run.finish("disconnected", "The simulator disconnected before finalization.")


if __name__ == "__main__":
    asyncio.run(serve())
