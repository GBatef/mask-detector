import os

datasets = {
    "train": r"C:\Users\atef\Desktop\bonus tp\dataset\train",
    "val": r"C:\Users\atef\Desktop\bonus tp\dataset\val",
    "test": r"C:\Users\atef\Desktop\bonus tp\dataset\test"
}
for name, path in datasets.items():
    mask_count = len(os.listdir(os.path.join(path, "mask")))
    no_mask_count = len(os.listdir(os.path.join(path, "no_mask")))
    total = mask_count + no_mask_count
    print(f"{name} -> mask: {mask_count}, no_mask: {no_mask_count}, total: {total}")