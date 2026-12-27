import sys
import onnxruntime
import torch

from pufferlib.ocean.torch import Wayformer

model = Wayformer()
model.load_state_dict(
    torch.load(
        sys.argv[1],
        map_location="cpu",
    )
)
model.eval()

example = torch.zeros((1, model.encoder.ego_dim + (63 + 200) * 7), dtype=torch.float32)
torch.onnx.export(model, (example,), "transformer.onnx", input_names=["input"], output_names=["longitudinal_jerk", "lateral_jerk", "value"])

print("testing inference")

ort = onnxruntime.InferenceSession("transformer.onnx", providers=[
            ("TensorrtExecutionProvider", {
                "trt_engine_cache_enable": True,
                "trt_fp16_enable": False
            })
        ])

print(ort.run(None, {"input": example.numpy()}))
