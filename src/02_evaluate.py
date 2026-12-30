"""02 - Evaluate the trained model on the held-out test split."""
import json, pathlib
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_small

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dataset-resized"
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

ck = torch.load(ROOT / "data" / "ckpt.pt", map_location="cpu")
classes = ck["classes"]
split = json.loads((ROOT / "data" / "split.json").read_text())

model = mobilenet_v3_small()
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model.load_state_dict(ck["model"]); model.eval()

for name in ("val", "test"):
    ds = datasets.ImageFolder(DATA, transform=tf)
    dl = DataLoader(Subset(ds, split[name]), batch_size=32, shuffle=False)
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    with torch.no_grad():
        for x, y in dl:
            p = model(x).argmax(1)
            for t, q in zip(y.tolist(), p.tolist()):
                cm[t, q] += 1
    if name != "test":
        print(name, "acc", round(float(np.trace(cm)/cm.sum()),4))
        continue
    rows = []
    for i, c in enumerate(classes):
        tp = cm[i,i]; fp = cm[:,i].sum()-tp; fn = cm[i,:].sum()-tp
        prec = tp/(tp+fp) if tp+fp else 0.0
        rec = tp/(tp+fn) if tp+fn else 0.0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
        rows.append({"class": c, "support": int(cm[i,:].sum()), "precision": round(prec,3),
                     "recall": round(rec,3), "f1": round(f1,3)})
    acc = float(np.trace(cm)/cm.sum())
    macro = float(np.mean([r["f1"] for r in rows]))
    # most frequent off-diagonal confusions
    conf = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i,j] > 0:
                conf.append({"true": classes[i], "predicted": classes[j], "count": int(cm[i,j])})
    conf.sort(key=lambda r: -r["count"])
    majority = max(r["support"] for r in rows)/int(cm.sum())
    out = {"test_size": int(cm.sum()), "accuracy": round(acc,4), "macro_f1": round(macro,4),
           "majority_class_accuracy": round(majority,4), "per_class": rows,
           "confusion_matrix": cm.tolist(), "classes": classes,
           "top_confusions": conf[:6],
           "history": ck.get("history", [])}
    (ROOT / "data" / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("test_size","accuracy","macro_f1","majority_class_accuracy")}, indent=1))
    for r in rows: print(r)
    print("top confusions:", conf[:5])
