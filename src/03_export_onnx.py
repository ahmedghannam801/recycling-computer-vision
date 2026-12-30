"""03 - Export the trained model to ONNX and check the export against PyTorch."""
import json, pathlib
import numpy as np, torch, torch.nn as nn, onnxruntime as ort
from torchvision.models import mobilenet_v3_small

ROOT = pathlib.Path(__file__).resolve().parents[1]
ck = torch.load(ROOT / "data" / "ckpt.pt", map_location="cpu")
classes = ck["classes"]
model = mobilenet_v3_small()
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model.load_state_dict(ck["model"]); model.eval()

out = ROOT / "site" / "model" / "trashnet.onnx"
out.parent.mkdir(parents=True, exist_ok=True)
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, str(out), input_names=["input"], output_names=["logits"],
                  opset_version=13, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  do_constant_folding=True)
print("onnx bytes:", out.stat().st_size)

sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
x = np.random.randn(4, 3, 224, 224).astype(np.float32)
a = sess.run(None, {"input": x})[0]
with torch.no_grad():
    b = model(torch.from_numpy(x)).numpy()
print("max abs diff torch vs onnx:", float(np.abs(a - b).max()))
print("argmax agree:", bool((a.argmax(1) == b.argmax(1)).all()))
