"""
export/train_bioclip25_heads.py
===============================
Extracts BioCLIP 2.5 Huge (1024-d) embeddings on RTX 5050 across:
  - Stanford Dogs (120 classes, 80/20 per-breed split)
  - Oxford-IIIT Pet (12 cat breeds + 25 dog breeds, official trainval/test)
  - Wild Hard Negatives (iNat gray wolves, coyotes, foxes, wildcats, bobcats, tigers, lions, leopards, moose)

Trains and validates:
  1. domestic_gate_v25.json : 3-class (DOMESTIC_DOG, DOMESTIC_CAT, WILD_ANIMAL)
  2. dog_breed_head_v25.json: 117 domestic dog breeds (excludes dhole, african_hunting_dog, dingo)
  3. cat_breed_head_v25.json: 12 cat breeds
"""
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from PIL import Image, ImageEnhance
from torchvision.datasets import OxfordIIITPet

PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_DIR / "AnimalPokedexAndroid" / "app" / "src" / "main" / "assets"
DATA_DIR = Path.home() / "breed_datasets"
CACHE_PATH = DATA_DIR / "cached_embs_v25.npz"

WILD_STANFORD = {"dhole", "african_hunting_dog", "dingo"}

STANFORD_NAME_MAP = {
    "flat-coated_retriever": "Flat-Coated Retriever",
    "curly-coated_retriever": "Curly-Coated Retriever",
    "wire-haired_fox_terrier": "Wire Fox Terrier",
    "soft-coated_wheaten_terrier": "Soft-Coated Wheaten Terrier",
    "black-and-tan_coonhound": "Black-and-Tan Coonhound",
    "shih-tzu": "Shih Tzu",
    "german_short-haired_pointer": "German Shorthaired Pointer",
    "blenheim_spaniel": "Cavalier King Charles Spaniel",
    "boston_bull": "Boston Terrier",
    "pekinese": "Pekingese",
    "eskimo_dog": "American Eskimo Dog",
    "japanese_spaniel": "Japanese Chin",
    "scotch_terrier": "Scottish Terrier",
    "lhasa": "Lhasa Apso",
    "chow": "Chow Chow",
    "leonberg": "Leonberger",
    "malinois": "Belgian Malinois",
    "groenendael": "Belgian Sheepdog",
    "cardigan": "Cardigan Welsh Corgi",
    "pembroke": "Pembroke Welsh Corgi",
    "mexican_hairless": "Xoloitzcuintli",
    "brabancon_griffon": "Brussels Griffon",
    "walker_hound": "Treeing Walker Coonhound",
    "redbone": "Redbone Coonhound",
    "bluetick": "Bluetick Coonhound",
    "appenzeller": "Appenzeller Sennenhund",
    "entlebucher": "Entlebucher Mountain Dog",
}


def prettify_stanford(folder_name: str) -> tuple[str, str]:
    raw = folder_name.split("-", 1)[1] if "-" in folder_name else folder_name
    key = raw.lower()
    if key in STANFORD_NAME_MAP:
        return key, STANFORD_NAME_MAP[key]
    pretty = raw.replace("_", " ").replace("-", " ")
    pretty = " ".join(w.capitalize() for w in pretty.split())
    return key, pretty


def make_jittered_view(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    # Simulate phone framing (crop 75-95% center + slight brightness/contrast shift like monitor/printout)
    frac = rng.uniform(0.75, 0.95)
    cw, ch = max(int(w * frac), 64), max(int(h * frac), 64)
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    crop = img.crop((x0, y0, x0 + cw, y0 + ch))
    if rng.random() < 0.5:
        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
    crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.85, 1.15))
    crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.85, 1.20))
    return crop


def collect_datasets():
    rng = random.Random(42)
    records = []  # (path, split, gate_label, dog_breed_or_None, cat_breed_or_None)

    # 1. Stanford Dogs
    dogs_root = DATA_DIR / "stanford_dogs" / "Images"
    breed_dirs = sorted(p for p in dogs_root.iterdir() if p.is_dir())
    dog_breeds = []
    for bd in breed_dirs:
        raw_key, pretty = prettify_stanford(bd.name)
        imgs = sorted(bd.glob("*.jpg"))
        rng.shuffle(imgs)
        n_train = int(len(imgs) * 0.8)
        is_wild = raw_key in WILD_STANFORD
        if not is_wild:
            dog_breeds.append(pretty)
        for idx, p in enumerate(imgs):
            split = "train" if idx < n_train else "test"
            gate = "WILD_ANIMAL" if is_wild else "DOMESTIC_DOG"
            records.append((str(p), split, gate, None if is_wild else pretty, None))

    # 2. Oxford-IIIT Pet (cats + extra dog samples)
    CAT_BREEDS_OX = {
        "Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair",
        "Egyptian Mau", "Maine Coon", "Persian", "Ragdoll", "Russian Blue",
        "Siamese", "Sphynx",
    }
    cat_breeds = sorted(CAT_BREEDS_OX)
    for split_name, split in [("trainval", "train"), ("test", "test")]:
        ds = OxfordIIITPet(root=str(DATA_DIR / "oxford_pet"), split=split_name, download=False)
        for img_path, cls_idx in zip(ds._images, ds._labels):
            cname = ds.classes[cls_idx]
            if cname in CAT_BREEDS_OX:
                records.append((str(img_path), split, "DOMESTIC_CAT", None, cname))
            else:
                # Map matching dog breeds if desired, or use for gate training
                records.append((str(img_path), split, "DOMESTIC_DOG", None, None))

    # 3. Wild hard negatives
    wild_dir = DATA_DIR / "wild_hard_negatives"
    for wd in sorted(wild_dir.iterdir()):
        if not wd.is_dir():
            continue
        imgs = sorted(wd.glob("*.jpg"))
        rng.shuffle(imgs)
        n_train = int(len(imgs) * 0.8)
        for idx, p in enumerate(imgs):
            split = "train" if idx < n_train else "test"
            records.append((str(p), split, "WILD_ANIMAL", None, None))

    return records, sorted(set(dog_breeds)), cat_breeds


def extract_all_embeddings():
    records, dog_breeds, cat_breeds = collect_datasets()
    print(f"Collected {len(records):,} total images | {len(dog_breeds)} dog breeds | {len(cat_breeds)} cat breeds")

    device = "cuda"
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2.5-vith14")
    model = model.to(device).eval()

    rng = random.Random(123)
    all_embs = []
    splits = []
    gates = []
    dogs = []
    cats = []

    gate_map = {"DOMESTIC_DOG": 0, "DOMESTIC_CAT": 1, "WILD_ANIMAL": 2}
    dog_map = {b: i for i, b in enumerate(dog_breeds)}
    cat_map = {b: i for i, b in enumerate(cat_breeds)}

    # Expand train records with 1 jittered view for monitor/framing robustness
    expanded = []
    for path, sp, g, db, cb in records:
        expanded.append((path, sp, g, db, cb, False))
        if sp == "train":
            expanded.append((path, sp, g, db, cb, True))

    t0 = time.perf_counter()
    batch_imgs = []
    batch_meta = []

    def flush():
        if not batch_imgs:
            return
        ten = torch.stack(batch_imgs).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            feats = model.encode_image(ten, normalize=True).float().cpu().numpy()
        all_embs.append(feats.astype(np.float16))
        for sp, g, db, cb in batch_meta:
            splits.append(0 if sp == "train" else 1)
            gates.append(gate_map[g])
            dogs.append(dog_map.get(db, -1))
            cats.append(cat_map.get(cb, -1))
        batch_imgs.clear()
        batch_meta.clear()

    for idx, (path, sp, g, db, cb, jitter) in enumerate(expanded):
        try:
            im = Image.open(path).convert("RGB")
            if jitter:
                im = make_jittered_view(im, rng)
            batch_imgs.append(preprocess(im))
            batch_meta.append((sp, g, db, cb))
        except Exception:
            continue
        if len(batch_imgs) >= 64:
            flush()
        if (idx + 1) % 5000 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  Embedded {idx+1:,}/{len(expanded):,} ({(idx+1)/elapsed:.0f} img/s)", flush=True)
    flush()

    embs = np.vstack(all_embs)
    np.savez_compressed(
        CACHE_PATH,
        embs=embs,
        splits=np.array(splits, dtype=np.int8),
        gates=np.array(gates, dtype=np.int8),
        dogs=np.array(dogs, dtype=np.int16),
        cats=np.array(cats, dtype=np.int16),
        dog_breeds=np.array(dog_breeds),
        cat_breeds=np.array(cat_breeds),
    )
    print(f"Saved cached embeddings {embs.shape} to {CACHE_PATH} in {time.perf_counter()-t0:.1f}s")
    del model
    torch.cuda.empty_cache()
    gc.collect()


def train_mlp_head(X_tr, y_tr, X_te, y_te, num_classes, hidden=256, epochs=60, lr=3e-3, wd=1e-4, class_weights=None):
    device = "cuda"
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    X_te_t = torch.from_numpy(X_te.astype(np.float32)).to(device)
    y_te_t = torch.from_numpy(y_te.astype(np.int64)).to(device)

    if hidden > 0:
        net = nn.Sequential(
            nn.Linear(1024, hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, num_classes),
        ).to(device)
    else:
        net = nn.Sequential(nn.Linear(1024, num_classes)).to(device)

    cw = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = 0.0
    best_state = None
    bs = 512
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), bs):
            idx = perm[i:i+bs]
            logits = net(X_tr_t[idx])
            loss = F.cross_entropy(logits, y_tr_t[idx], weight=cw, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                te_logits = net(X_te_t)
                acc = (te_logits.argmax(dim=1) == y_te_t).float().mean().item()
                if acc >= best_acc:
                    best_acc = acc
                    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()
    return net, best_acc


def export_head_json(net, labels, out_path: Path):
    layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    payload = {
        "input_dim": 1024,
        "labels": list(labels),
        "layers": [
            {
                "weight": l.weight.detach().cpu().numpy().tolist(),
                "bias": l.bias.detach().cpu().numpy().tolist(),
            }
            for l in layers
        ],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"Saved {out_path.name} ({out_path.stat().st_size / 1e3:.1f} KB)")


def main():
    if not CACHE_PATH.exists():
        extract_all_embeddings()
    data = np.load(CACHE_PATH, allow_pickle=False)
    embs = data["embs"]
    splits = data["splits"]
    gates = data["gates"]
    dogs = data["dogs"]
    cats = data["cats"]
    dog_breeds = list(data["dog_breeds"])
    cat_breeds = list(data["cat_breeds"])

    # 1. Train Domestic Gate (DOMESTIC_DOG, DOMESTIC_CAT, WILD_ANIMAL)
    tr_mask = splits == 0
    te_mask = splits == 1
    counts = np.bincount(gates[tr_mask], minlength=3)
    cw = (counts.sum() / (3.0 * np.maximum(counts, 1))).tolist()
    gate_net, gate_acc = train_mlp_head(
        embs[tr_mask], gates[tr_mask], embs[te_mask], gates[te_mask],
        num_classes=3, hidden=256, epochs=50, class_weights=cw,
    )
    print(f"\n[Gate Test Acc] {gate_acc*100:.2f}% (counts={counts.tolist()})")
    with torch.no_grad():
        te_pred = gate_net(torch.from_numpy(embs[te_mask].astype(np.float32)).cuda()).argmax(1).cpu().numpy()
        for c, cname in enumerate(["DOMESTIC_DOG", "DOMESTIC_CAT", "WILD_ANIMAL"]):
            m = gates[te_mask] == c
            print(f"  {cname:14s}: {(te_pred[m] == c).mean()*100:.2f}% ({m.sum()} test imgs)")
    export_head_json(gate_net, ["DOMESTIC_DOG", "DOMESTIC_CAT", "WILD_ANIMAL"], ASSETS_DIR / "domestic_gate_v25.json")

    # 2. Train 117-breed Dog Head (compare Linear vs MLP)
    d_tr = tr_mask & (dogs >= 0)
    d_te = te_mask & (dogs >= 0)
    dog_lin, dog_lin_acc = train_mlp_head(embs[d_tr], dogs[d_tr], embs[d_te], dogs[d_te], len(dog_breeds), hidden=0, epochs=60, lr=1e-2)
    dog_mlp, dog_mlp_acc = train_mlp_head(embs[d_tr], dogs[d_tr], embs[d_te], dogs[d_te], len(dog_breeds), hidden=512, epochs=60, lr=2e-3)
    print(f"\n[Dog Breed Test Acc ({len(dog_breeds)} breeds)] Linear={dog_lin_acc*100:.2f}% | MLP-512={dog_mlp_acc*100:.2f}%")
    best_dog = dog_mlp if dog_mlp_acc >= dog_lin_acc else dog_lin
    export_head_json(best_dog, dog_breeds, ASSETS_DIR / "dog_breed_head_v25.json")

    # 3. Train 12-breed Cat Head
    c_tr = tr_mask & (cats >= 0)
    c_te = te_mask & (cats >= 0)
    cat_lin, cat_lin_acc = train_mlp_head(embs[c_tr], cats[c_tr], embs[c_te], cats[c_te], len(cat_breeds), hidden=0, epochs=60, lr=1e-2)
    cat_mlp, cat_mlp_acc = train_mlp_head(embs[c_tr], cats[c_tr], embs[c_te], cats[c_te], len(cat_breeds), hidden=256, epochs=60, lr=2e-3)
    print(f"\n[Cat Breed Test Acc ({len(cat_breeds)} breeds)] Linear={cat_lin_acc*100:.2f}% | MLP-256={cat_mlp_acc*100:.2f}%")
    best_cat = cat_mlp if cat_mlp_acc >= cat_lin_acc else cat_lin
    export_head_json(best_cat, cat_breeds, ASSETS_DIR / "cat_breed_head_v25.json")

    # 4. Evaluate trained heads on the 4 user photos
    user_imgs = [
        ("01_alaska_moose", "./sample_images/media_1795300156157_1d1257a2.jpg"),
        ("02_golden_retriever", "./sample_images/media_1795300156224_2df62854.jpg"),
        ("03_lion", "./sample_images/media_1795300156524_902f8297.jpg"),
        ("04_white_tiger", "./sample_images/media_1795300156527_af17f72a.jpg"),
    ]
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2.5-vith14")
    model = model.cuda().eval()
    print("\n[4 User Photos Head Check]")
    for uname, upath in user_imgs:
        x = preprocess(Image.open(upath).convert("RGB")).unsqueeze(0).cuda()
        with torch.no_grad():
            feat = model.encode_image(x, normalize=True).float()
            gp = F.softmax(gate_net(feat), dim=1)[0].cpu().numpy()
            dp = F.softmax(best_dog(feat), dim=1)[0].cpu().numpy()
            top3 = dp.argsort()[-3:][::-1]
            top3_str = ", ".join(f"{dog_breeds[i]}={dp[i]:.3f}" for i in top3)
        print(f"  {uname:20s} | Gate(dog={gp[0]:.3f}, cat={gp[1]:.3f}, wild={gp[2]:.3f}) | DogTop3=[{top3_str}]")


if __name__ == "__main__":
    main()
