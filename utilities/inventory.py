import os

ROOT = "/content/drive/MyDrive/AquaVision/ML-Project Datasets"
MAX_DEPTH = 3
SHOW = 4  # example filenames shown per folder

def walk(path, depth=0):
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except Exception as ex:
        print("  " * depth + f"[cannot open: {ex}]"); return
    files = [e.name for e in entries if e.is_file()]
    dirs = [e for e in entries if e.is_dir()]
    exts = sorted({os.path.splitext(f)[1].lower() for f in files})
    label = os.path.basename(path) or path
    print("  " * depth + f"{label}/  files={len(files)} {exts if files else ''}")
    for f in files[:SHOW]:
        print("  " * (depth + 1) + f)
    if depth < MAX_DEPTH:
        for d in dirs[:15]:
            walk(d.path, depth + 1)
        if len(dirs) > 15:
            print("  " * (depth + 1) + f"... and {len(dirs) - 15} more folders")

walk(ROOT)
