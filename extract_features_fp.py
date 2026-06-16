import torch
import torch.nn as nn
import torchvision.transforms as transforms
import openslide
import numpy as np
import h5py
import os
import glob
from PIL import Image
from tqdm import tqdm
import torchvision.models as models
import time
# torch.set_num_threads(os.cpu_count())
# torch.set_num_interop_threads(os.cpu_count())

# --- config ---
# PATCH_DIR   = 'data/patches_test'          # 10-slide test
# SLIDE_DIR = 'data/raw_wsi_test'            # 10-slide test
# FEAT_DIR    = 'data/features_test/resnet50' # 10-slide test
PATCH_DIR   = '/home/ananya/lpl_poc/CLAM/Patches_fullDataset'
SLIDE_DIR   = '/home/ananya/lpl_poc/data_directory'
FEAT_DIR    = '/home/ananya/lpl_poc/CLAM/features_fullDataset/tumor_vs_normal_resnet_features'
# BATCH_SIZE  = 256
BATCH_SIZE  = 32
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(FEAT_DIR, exist_ok=True)

# --- model ---
def build_encoder():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    # remove final classification layer — use penultimate layer as feature vector
    model = nn.Sequential(*list(model.children())[:-1])
    model.eval()
    return model.to(DEVICE)

# --- transforms ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# def extract_features_for_slide(slide_path, h5_path, model):
#     slide_name = os.path.basename(slide_path).replace('.svs', '')
#     feat_path  = os.path.join(FEAT_DIR, f'{slide_name}.pt')

#     if os.path.exists(feat_path):
#         print(f"  SKIP (exists): {slide_name[:60]}")
#         return
#     slide = openslide.OpenSlide(slide_path)

#     with h5py.File(h5_path, 'r') as f:
#         coords       = f['coords'][:]
#         extract_size = int(f.attrs['extract_size'])   # 512 for 40x, 256 for 20x
#         needs_resize = bool(f.attrs['needs_resize'])  # True for 40x
#         patch_level  = int(f.attrs['patch_level'])    # always 0

#     all_features = []

#     # process in batches
#     for batch_start in range(0, len(coords), BATCH_SIZE):
#         batch_coords = coords[batch_start:batch_start + BATCH_SIZE]
#         batch_imgs   = []

#         for x, y in batch_coords:
#             # read at correct extract size from level 0
#             patch = slide.read_region(
#                 (int(x), int(y)), patch_level, (extract_size, extract_size)
#             )
#             patch = patch.convert('RGB')

#             # resize 40x patches from 512 to 256 to match 20x spatial resolution
#             if needs_resize:
#                 patch = patch.resize((256, 256), Image.LANCZOS)

#             batch_imgs.append(transform(patch))

#         batch_tensor = torch.stack(batch_imgs).to(DEVICE)

#         with torch.no_grad():
#             feats = model(batch_tensor)         # [B, 2048, 1, 1]
#             feats = feats.squeeze(-1).squeeze(-1)  # [B, 2048]

#         all_features.append(feats.cpu())

#     all_features = torch.cat(all_features, dim=0)  # [N, 2048]
#     torch.save(all_features, feat_path)

#     print(f"  OK | {all_features.shape} | {slide_name[:60]}")
#     slide.close()


def extract_features_for_slide(slide_path, h5_path, model):
    slide_name = os.path.basename(slide_path).replace('.svs', '')
    feat_path  = os.path.join(FEAT_DIR, f'{slide_name}.pt')

    if os.path.exists(feat_path):
        print(f"  SKIP (exists): {slide_name[:60]}")
        return

    start = time.time()  # ← timer starts here, after skip check

    slide = openslide.OpenSlide(slide_path)

    with h5py.File(h5_path, 'r') as f:
        coords       = f['coords'][:]
        extract_size = int(f.attrs['extract_size'])
        needs_resize = bool(f.attrs['needs_resize'])
        patch_level  = int(f.attrs['patch_level'])

    all_features = []

    for batch_start in range(0, len(coords), BATCH_SIZE):
        batch_coords = coords[batch_start:batch_start + BATCH_SIZE]
        batch_imgs   = []

        for x, y in batch_coords:
            patch = slide.read_region(
                (int(x), int(y)), patch_level, (extract_size, extract_size)
            )
            patch = patch.convert('RGB')

            if needs_resize:
                patch = patch.resize((256, 256), Image.LANCZOS)

            batch_imgs.append(transform(patch))

        batch_tensor = torch.stack(batch_imgs).to(DEVICE)

        with torch.no_grad():
            feats = model(batch_tensor)
            feats = feats.squeeze(-1).squeeze(-1)

        all_features.append(feats.cpu())

    all_features = torch.cat(all_features, dim=0)  # [N, 2048]
    torch.save(all_features, feat_path)

    elapsed   = time.time() - start  # ← timer ends here
    n_patches = all_features.shape[0]
    print(f"  OK | {all_features.shape} | {elapsed:.1f}s | "
          f"{n_patches/elapsed:.1f} patches/sec | {slide_name[:50]}")

    slide.close()
# --- main ---
print(f"Device: {DEVICE}")
print(f"Loading encoder...")
model = build_encoder()
print(f"Encoder ready\n")

h5_files = sorted(glob.glob(os.path.join(PATCH_DIR, '*.h5')))
print(f"Found {len(h5_files)} H5 files\n")

failed = []
for h5_path in tqdm(h5_files, desc='Slides'):
    slide_name = os.path.basename(h5_path).replace('.h5', '')
    slide_path = os.path.join(SLIDE_DIR, f'{slide_name}.svs')

    if not os.path.exists(slide_path):
        print(f"  WARNING - SVS not found: {slide_name[:60]}")
        failed.append(slide_name)
        continue

    try:
        extract_features_for_slide(slide_path, h5_path, model)
    except Exception as e:
        print(f"  ERROR: {slide_name[:60]} | {e}")
        failed.append(slide_name)

print(f"\nDone.")
print(f"Features saved to: {FEAT_DIR}")
if failed:
    print(f"\nFailed ({len(failed)}):")
    for s in failed:
        print(f"  {s}")
else:
    print("All slides completed successfully.")