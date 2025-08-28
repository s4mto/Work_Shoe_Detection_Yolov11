import os, shutil, argparse, yaml
from pathlib import Path

def copy_tree(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    if src.exists():
        for p in src.iterdir():
            if p.is_file():
                shutil.copy2(p, dst / p.name)

def main(src_root: Path, dst_root: Path):
    split_map = {"train": "train", "val": "val", "valid": "val", "test": "test"}

    for rf_split, our_split in split_map.items():
        a_imgs = src_root / rf_split / "images"
        a_lbls = src_root / rf_split / "labels"
        b_imgs = src_root / "images" / rf_split
        b_lbls = src_root / "labels" / rf_split
        src_imgs = a_imgs if a_imgs.exists() else b_imgs
        src_lbls = a_lbls if a_lbls.exists() else b_lbls
        if not src_imgs.exists() or not src_lbls.exists():
            continue
        dst_imgs = dst_root / "images" / our_split
        dst_lbls = dst_root / "labels" / our_split
        print(f"Copying {rf_split} → {our_split}")
        copy_tree(src_imgs, dst_imgs)
        copy_tree(src_lbls, dst_lbls)

    # write normalized data.yaml
    data_yaml_in = src_root / "data.yaml"
    names, nc = ["work_shoes"], 1
    if data_yaml_in.exists():
        try:
            d = yaml.safe_load(data_yaml_in.read_text(encoding="utf-8"))
            names = d.get("names", names)
            nc = d.get("nc", len(names))
        except Exception:
            pass
    data = {
        "train": "datasets/images/train",
        "val":   "datasets/images/val",
        "test":  "datasets/images/test",
        "nc": nc,
        "names": names,
    }
    out = dst_root / "data.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"Wrote {out}")

    # safety: drop images without labels
    for split in ("train","val","test"):
        imgs = (dst_root/"images"/split)
        lbls = (dst_root/"labels"/split)
        removed = 0
        if imgs.exists() and lbls.exists():
            for img in imgs.glob("*.*"):
                if not (lbls / (img.stem + ".txt")).exists():
                    img.unlink(missing_ok=True); removed += 1
        if removed:
            print(f"{split}: removed {removed} unlabeled images")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to extracted Roboflow export")
    ap.add_argument("--dst", default="datasets", help="destination datasets folder")
    args = ap.parse_args()
    main(Path(args.src), Path(args.dst))