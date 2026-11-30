import sys
import numpy as np
import onnxruntime
import torch
from types import SimpleNamespace

from pufferlib.ocean.torch import Wayformer

env_metadata = SimpleNamespace(
    dynamics_model="classic",
    single_action_space=SimpleNamespace(nvec=torch.tensor([7, 13])),
)
model = Wayformer(env_metadata)
model.load_state_dict(
    torch.load(
        sys.argv[1],
        map_location="cpu",
    )
)
model.eval()

torch.onnx.export(model, (torch.zeros((1, 1941), dtype=torch.float32),), "transformer.onnx", input_names=["input"], output_names=["acceleration", "steering", "value"])

print("testing inference")

ort = onnxruntime.InferenceSession("transformer.onnx", providers=[
            ("TensorrtExecutionProvider", {
                "trt_engine_cache_enable": True,
                "trt_fp16_enable": False
            })
        ])

print(ort.run(None, {"input": np.zeros((1, 1941), dtype=np.float32)}))
