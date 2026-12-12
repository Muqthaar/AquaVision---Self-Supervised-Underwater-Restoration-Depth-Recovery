"""Copy a small, scene-split, 256x256 subset of ULVStereo from Drive to Colab's fast local disk.

Reads the folder YOUR cells created:
    ML-Project Datasets/ULVStereo_JPEG/ULVStereo_jpeg/ULV1/LL/1.jpg ... ULV10/NL/....jpg
Writes:
    /content/ulv_small/{train,val,test}/{LL,NL}/ULV3_17.png ...
Whole scenes are held out (never frames), so test images never resemble training images.
"""
import os, re, cv2

SRC = "/content/drive/MyDrive/AquaVision/ML-Project Datasets/ULVStereo_JPEG/ULVStereo_jpeg"
DST = "/content/ulv_small"
SIZE = 256
PER_SCENE = 150                      # pairs kept per scene, spread evenly over the video
VAL_SCENES  = ["ULV8"]               # held out for tuning
TEST_SCENES = ["ULV9", "ULV10"]      # held out for the final result only


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def main(src=SRC, dst=DST, size=SIZE, per_scene=PER_SCENE, val_scenes=VAL_SCENES, test_scenes=TEST_SCENES):
    scenes = sorted((d for d in os.listdir(src)
                     if d.startswith("ULV") and os.path.isdir(os.path.join(src, d))), key=natural_key)
    print("scenes found:", len(scenes), scenes)
    for s in list(val_scenes) + list(test_scenes):
        assert s in scenes, f"{s} not found in {src}"

    def split_of(sc):
        return "test" if sc in test_scenes else "val" if sc in val_scenes else "train"

    def load(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        assert img is not None, f"could not read {path}"
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)   # INTER_AREA = right choice for shrinking

    counts = {"train": 0, "val": 0, "test": 0}
    for sc in scenes:
        ll_dir, nl_dir = os.path.join(src, sc, "LL"), os.path.join(src, sc, "NL")
        names = sorted((n for n in os.listdir(ll_dir)
                        if n.lower().endswith(".jpg") and os.path.exists(os.path.join(nl_dir, n))),
                       key=natural_key)                          # matched pairs only
        if not names:
            print("WARNING: no matched pairs in", sc); continue
        step = max(1, len(names) // per_scene)
        chosen = names[::step][:per_scene]
        sp = split_of(sc)
        for k in ("LL", "NL"):
            os.makedirs(os.path.join(dst, sp, k), exist_ok=True)
        for n in chosen:
            stem = f"{sc}_{os.path.splitext(n)[0]}.png"
            cv2.imwrite(os.path.join(dst, sp, "LL", stem), load(os.path.join(ll_dir, n)))
            cv2.imwrite(os.path.join(dst, sp, "NL", stem), load(os.path.join(nl_dir, n)))
            counts[sp] += 1
        print(f"{sc}: matched {len(names)}, kept {len(chosen)} -> {sp}")

    print("pairs written:", counts)
    for sp in counts:
        a = sorted(os.listdir(os.path.join(dst, sp, "LL")))
        b = sorted(os.listdir(os.path.join(dst, sp, "NL")))
        assert a == b and len(a) > 0, f"{sp}: LL/NL mismatch or empty"
    print("OK: LL and NL filenames match in every split")


if __name__ == "__main__":
    main()
