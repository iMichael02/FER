"""Train a small CNN on FER2013 (48x48 grayscale, 7 classes) and export it to ONNX.

Usage: python train.py --data data --epochs 40 --out models/fer_cnn.onnx
Model selection uses a validation split carved from train/; test/ is only scored at the end.
"""
import argparse, glob, json, os, time
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def load_split(root):
    xs, ys = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted(glob.glob(f"{root}/{c}/*.jpg")):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            xs.append(cv2.resize(img, (48, 48)) if img.shape != (48, 48) else img)
            ys.append(i)
    return np.stack(xs), np.array(ys)


class Faces(Dataset):
    def __init__(self, x, y, augment):
        self.x, self.y, self.augment = x, y, augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i]
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            M = cv2.getRotationMatrix2D((24, 24), np.random.uniform(-12, 12), np.random.uniform(0.9, 1.1))
            M[:, 2] += np.random.uniform(-3, 3, 2)
            img = cv2.warpAffine(np.ascontiguousarray(img), M, (48, 48), borderMode=cv2.BORDER_REPLICATE)
        t = torch.from_numpy(np.ascontiguousarray(img)).float().div(255).sub(0.5).div(0.5).unsqueeze(0)
        return t, int(self.y[i])


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class FerCNN(nn.Module):
    def __init__(self, n=7):
        super().__init__()
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        preds.append(model(x).argmax(1)); ys.append(y)
    p, y = torch.cat(preds), torch.cat(ys)
    return (p == y).float().mean().item(), p.numpy(), y.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default="models/fer_cnn.onnx")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    torch.set_num_threads(os.cpu_count())

    x, y = load_split(f"{a.data}/train")
    xt, yt = load_split(f"{a.data}/test")
    idx = np.random.permutation(len(x)); nv = len(x) // 10
    vi, ti = idx[:nv], idx[nv:]
    print(f"train {len(ti)}  val {nv}  test {len(xt)}", flush=True)
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, num_workers=4, persistent_workers=sh)
    tl = mk(Faces(x[ti], y[ti], True), True)
    vl = mk(Faces(x[vi], y[vi], False), False)
    tel = mk(Faces(xt, yt, False), False)

    model = FerCNN()
    print("params:", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * len(tl))
    counts = np.bincount(y[ti], minlength=7)
    w = torch.tensor((counts.sum() / counts / 7) ** 0.5, dtype=torch.float32)  # softened class weights
    best, best_state = 0, None
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); loss_sum = 0
        for xb, yb in tl:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=0.1)
            loss.backward(); opt.step(); sched.step(); loss_sum += loss.item()
        va, _, _ = evaluate(model, vl)
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"ep {ep+1:2d}/{a.epochs} loss {loss_sum/len(tl):.3f} val {va:.3f} best {best:.3f} ({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    acc, p, yy = evaluate(model, tel)
    per = {c: float((p[yy == i] == i).mean()) for i, c in enumerate(CLASSES)}
    print(f"\nTEST accuracy {acc:.4f}  macro {np.mean(list(per.values())):.4f}\n{json.dumps(per, indent=1)}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 48, 48), a.out, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    json.dump({"classes": CLASSES, "val_acc": best, "test_acc": acc, "per_class": per},
              open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
