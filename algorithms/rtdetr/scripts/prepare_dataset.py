#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, glob, json, csv, hashlib, random, shutil, argparse
import xml.etree.ElementTree as ET
from collections import Counter
from PIL import Image
from tqdm import tqdm
import cv2

CLASS_MAP = {"hat": 0, "person": 1}
YOLO_NAMES = {0: "helmet", 1: "no_helmet"}
SPLIT_RATIO = (0.7, 0.15, 0.15)
SEED = 42
MIN_BOX_SIDE = 4
MIN_BOX_AREA_NORM = 0.0005

def md5_file(path, chunk=8192):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()

def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    w = int(float(root.find("size/width").text))
    h = int(float(root.find("size/height").text))
    objs = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text)
        y1 = float(bb.find("ymin").text)
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        objs.append((name, x1, y1, x2, y2))
    return w, h, objs

def voc_to_yolo_lines(w, h, objs, stats):
    lines = []
    for name, x1, y1, x2, y2 in objs:
        if name not in CLASS_MAP:
            stats["unknown_class"] += 1
            continue
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(w), x2), min(float(h), y2)
        if x2 <= x1 or y2 <= y1:
            stats["invalid_box"] += 1
            continue
        bw, bh = x2 - x1, y2 - y1
        if bw < MIN_BOX_SIDE or bh < MIN_BOX_SIDE:
            stats["tiny_box"] += 1
            continue
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        nw = bw / w
        nh = bh / h
        if nw * nh < MIN_BOX_AREA_NORM:
            stats["tiny_box"] += 1
            continue
        lines.append(f"{CLASS_MAP[name]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="VOC2028")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--clean_txt", default="clean/labels")
    ap.add_argument("--vis_num", type=int, default=16)
    args = ap.parse_args()

    ann_dir = os.path.join(args.root, "Annotations")
    img_dir = os.path.join(args.root, "JPEGImages")
    out_dir = args.out
    clean_txt = args.clean_txt

    for d in [clean_txt,
              os.path.join(out_dir, "images/train"), os.path.join(out_dir, "images/val"), os.path.join(out_dir, "images/test"),
              os.path.join(out_dir, "labels/train"), os.path.join(out_dir, "labels/val"), os.path.join(out_dir, "labels/test"),
              os.path.join(out_dir, "vis"), os.path.join(out_dir, "stats")]:
        os.makedirs(d, exist_ok=True)

    stats = Counter()
    cls_counter = Counter()
    size_counter = Counter()
    hashes = {}
    corrupted = []

    xmls = sorted(glob.glob(os.path.join(ann_dir, "*.xml")))
    jpgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    stats["xml_total"] = len(xmls)
    stats["img_total"] = len(jpgs)

    xml_stems = {os.path.splitext(os.path.basename(x))[0] for x in xmls}
    jpg_stems = {os.path.splitext(os.path.basename(j))[0] for j in jpgs}
    stats["orphan_ann"] = len(xml_stems - jpg_stems)
    stats["orphan_img"] = len(jpg_stems - xml_stems)

    valid_stems = []
    for stem in tqdm(sorted(xml_stems & jpg_stems), desc="清洗+转换"):
        xml_path = os.path.join(ann_dir, stem + ".xml")
        img_path = os.path.join(img_dir, stem + ".jpg")

        try:
            with Image.open(img_path) as im:
                im.verify()
        except Exception:
            corrupted.append(stem)
            stats["corrupted"] += 1
            continue

        h = md5_file(img_path)
        if h in hashes:
            stats["duplicate"] += 1
            continue
        hashes[h] = stem

        try:
            w, hh, objs = parse_voc(xml_path)
        except Exception:
            stats["xml_parse_error"] += 1
            continue

        size_counter[(w, hh)] += 1
        if not objs:
            stats["empty_annotation"] += 1

        for name, *_ in objs:
            if name in CLASS_MAP:
                cls_counter[name] += 1

        lines = voc_to_yolo_lines(w, hh, objs, stats)
        with open(os.path.join(clean_txt, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))

        valid_stems.append(stem)
        stats["valid_images"] += 1
        stats["valid_boxes"] += len(lines)

    random.seed(SEED)
    random.shuffle(valid_stems)
    n = len(valid_stems)
    n_train = int(n * SPLIT_RATIO[0])
    n_val = int(n * SPLIT_RATIO[1])
    splits = {
        "train": valid_stems[:n_train],
        "val": valid_stems[n_train:n_train + n_val],
        "test": valid_stems[n_train + n_val:],
    }

    split_json = {}
    for sp, stems in splits.items():
        split_json[sp] = stems
        for stem in stems:
            shutil.copy(os.path.join(img_dir, stem + ".jpg"), os.path.join(out_dir, "images", sp, stem + ".jpg"))
            src_txt = os.path.join(clean_txt, stem + ".txt")
            if os.path.exists(src_txt):
                shutil.copy(src_txt, os.path.join(out_dir, "labels", sp, stem + ".txt"))

    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(split_json, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "data.yaml"), "w") as f:
        f.write(f"path: ./{out_dir}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("names:\n")
        for k, v in YOLO_NAMES.items():
            f.write(f"  {k}: {v}\n")

    stats["class_hat"] = cls_counter.get("hat", 0)
    stats["class_person"] = cls_counter.get("person", 0)
    stats["split_train"] = len(splits["train"])
    stats["split_val"] = len(splits["val"])
    stats["split_test"] = len(splits["test"])
    stats["boxes_per_img_avg"] = round(stats["valid_boxes"] / max(stats["valid_images"], 1), 2)

    stats_dict = dict(stats)
    stats_dict["resolution_top10"] = [[f"{w}x{h}", c] for (w, h), c in size_counter.most_common(10)]
    stats_dict["class_distribution"] = dict(cls_counter)

    with open(os.path.join(out_dir, "stats", "stats.json"), "w") as f:
        json.dump(stats_dict, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "stats", "stats.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["metric", "value"])
        for k, v in stats_dict.items():
            if not isinstance(v, (list, dict)):
                wr.writerow([k, v])
        wr.writerow(["class_hat", stats_dict["class_hat"]])
        wr.writerow(["class_person", stats_dict["class_person"]])

    vis_stems = random.sample(valid_stems, min(args.vis_num, len(valid_stems)))
    for stem in vis_stems:
        img = cv2.imread(os.path.join(img_dir, stem + ".jpg"))
        h, w = img.shape[:2]
        txt = os.path.join(clean_txt, stem + ".txt")
        with open(txt) as f:
            for line in f:
                if not line.strip():
                    continue
                c, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
                x1 = int((cx - bw / 2) * w); y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w); y2 = int((cy + bh / 2) * h)
                color = (0, 255, 0) if c == "0" else (0, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, YOLO_NAMES[int(c)], (x1, max(y1 - 5, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(os.path.join(out_dir, "vis", stem + ".jpg"), img)

    print("\n===== 完成 =====")
    print(json.dumps(stats_dict, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()