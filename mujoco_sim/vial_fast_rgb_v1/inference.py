"""Optional CUDA graph for the frozen transfer actors with fixed batch-one inputs."""
import numpy as np
import torch


LAYOUT = [("rgb", "u1", (96, 96, 6)), ("crop", "u1", (96, 96, 3)),
          ("addr", "i8", (6,)), ("command", "f4", (8,)), ("hidden", "f4", (128,))]
ROW = np.dtype(LAYOUT)


class LocalGraph:
    """Pack the actor inputs into one pinned transfer. Keep output history independent."""

    @torch.inference_mode()
    def __init__(self, model):
        model = model.cuda()
        self.pinned = torch.empty((1, ROW.itemsize), dtype=torch.uint8, pin_memory=True)
        self.inputs = self.pinned.numpy().reshape(-1).view(ROW)
        self.buffer = torch.zeros_like(self.pinned, device="cuda")
        self.output = torch.empty((1, 134), dtype=torch.float32, pin_memory=True)
        args = []
        for name, dtype, shape in LAYOUT:
            field_type, offset = ROW.fields[name]
            field = self.buffer[:, offset:offset+field_type.itemsize]
            torch_dtype = torch.from_numpy(np.empty(0, dtype)).dtype
            args.append(field.view(torch_dtype).reshape(1, *shape))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                model(*args)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result = torch.cat(model(*args), dim=1)
        # Captured graph nodes retain raw pointers to the frozen parameters.
        self.model = model

    def __call__(self, *tensors):
        for key, value in zip(ROW.names, tensors, strict=True):
            self.inputs[key][:] = value.numpy()
        self.buffer.copy_(self.pinned, non_blocking=True)
        self.graph.replay()
        self.output.copy_(self.result)
        history = self.output.clone()
        return history[:, :6], history[:, 6:]
