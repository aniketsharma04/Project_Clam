import openslide
import numpy as np
import h5py
import os
import glob
import pandas as pd
from PIL import Image

WSI_DIR = '/home/navyug/lal_path_labs/slides_flat'
PATCH_SAVE_DIR = 'data/patches'
STITCH_SAVE_DIR = 'data/patches/stitches'
TARGET_MPP = 0.5
PATCH_SIZE = 256       # output patch size in pixels
TISSUE_THRESHOLD = 210 # pixels above this mean are background
SEG_LEVEL = 2          # thumbnail level used for tissue segmentation

os.makedirs(PATCH_SAVE_DIR, exist_ok=True)
os.makedirs(STITCH_SAVE_DIR, exist_ok=True)

def get_tissue_mask(slide, seg_level=SEG_LEVEL):
    """Generate a binary tissue mask from a downsampled level."""
    img = slide.read_region((0, 0), seg_level, slide.level_dimensions[seg_level])
    img_np = np.array(img.convert('RGB'))
    # tissue = not background (background is near-white)
    r, g, b = img_np[:,:,0], img_np[:,:,1], img_np[:,:,2]
    mask = (img_np.mean(axis=2) < TISSUE_THRESHOLD) & (r > 10) & (g > 10) & (b > 10)
    return mask, slide.level_downsamples[seg_level]

def get_patch_params(slide):
    """
    Determine extract size and level based on slide MPP.
    - 20x slides (MPP ~0.5): extract 256x256 at level 0, no resize
    - 40x slides (MPP ~0.25): extract 512x512 at level 0, resize to 256x256
    Returns: (extract_size, extract_level, needs_resize)
    """
    mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, -1))
    if mpp < 0 :
        raise ValueError(f"MPP not found in slide properties")
    if mpp < 0.35:
        # 40x slide
        return 512, 0, True
    else:
        # 20x slide
        return 256, 0, False

def process_slide(slide_path):
    slide_name = os.path.basename(slide_path).replace('.svs', '')
    h5_path = os.path.join(PATCH_SAVE_DIR, f'{slide_name}.h5')

    # skip if already processed
    if os.path.exists(h5_path):
        print(f"  SKIP (already exists): {slide_name[:50]}")
        return

    slide = openslide.OpenSlide(slide_path)
    extract_size, extract_level, needs_resize = get_patch_params(slide)
    mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X))

    # get tissue mask and its downsample factor relative to level 0
    tissue_mask, seg_downsample = get_tissue_mask(slide)
    mask_h, mask_w = tissue_mask.shape

    # step size in level 0 pixels
    # for 40x slides we step by 512 (one full extract_size) to avoid overlap
    step_size = extract_size
    slide_w, slide_h = slide.level_dimensions[extract_level]

    coords = []

    for y in range(0, slide_h - extract_size + 1, step_size):
        for x in range(0, slide_w - extract_size + 1, step_size):
            # map patch centre to mask coordinates
            cx = int((x + extract_size / 2) / seg_downsample)
            cy = int((y + extract_size / 2) / seg_downsample)

            # clamp to mask bounds
            cx = min(cx, mask_w - 1)
            cy = min(cy, mask_h - 1)

            if tissue_mask[cy, cx]:
                coords.append([x, y])

    if len(coords) == 0:
        print(f"  WARNING - no tissue patches found: {slide_name[:50]}")
        slide.close()
        return

    coords = np.array(coords)

    # save H5 — coords only, CLAM reads pixels from WSI directly
    # store extract_size and needs_resize as attributes so
    # the feature extraction step knows how to read each slide
    with h5py.File(h5_path, 'w') as f:
        f.create_dataset('coords', data=coords)
        f.attrs['patch_size'] = PATCH_SIZE          # output size (always 256)
        f.attrs['extract_size'] = extract_size       # size to read from WSI
        f.attrs['needs_resize'] = int(needs_resize)  # 1 if 40x, 0 if 20x
        f.attrs['mpp'] = mpp
        f.attrs['slide_name'] = slide_name
        f.attrs['patch_level'] = extract_level

    print(f"  OK | {len(coords):5d} patches | MPP={mpp:.4f} | "
          f"{'40x->resize' if needs_resize else '20x-native'} | "
          f"{slide_name[:50]}")

    # generate stitch thumbnail for QC
    generate_stitch(slide, coords, extract_size, needs_resize, slide_name)
    slide.close()

def generate_stitch(slide, coords, extract_size, needs_resize, slide_name):
    """
    Create a thumbnail-sized overview with patch locations marked.
    Samples up to 100 patches evenly and stitches them into a grid PNG.
    """
    n_sample = min(100, len(coords))
    indices = np.linspace(0, len(coords) - 1, n_sample, dtype=int)
    sampled = coords[indices]

    thumb_size = 256
    patches_per_row = 10
    rows = (n_sample + patches_per_row - 1) // patches_per_row
    canvas = Image.new('RGB', (thumb_size * patches_per_row, thumb_size * rows), (255, 255, 255))

    for i, (x, y) in enumerate(sampled):
        patch = slide.read_region((int(x), int(y)), 0, (extract_size, extract_size))
        patch = patch.convert('RGB')
        if needs_resize:
            patch = patch.resize((thumb_size, thumb_size), Image.LANCZOS)
        else:
            patch = patch.resize((thumb_size, thumb_size), Image.LANCZOS)
        row, col = divmod(i, patches_per_row)
        canvas.paste(patch, (col * thumb_size, row * thumb_size))

    stitch_path = os.path.join(STITCH_SAVE_DIR, f'{slide_name}.png')
    canvas.save(stitch_path)

# --- main ---
slides = sorted(glob.glob(os.path.join(WSI_DIR, '*.svs')))
print(f"Found {len(slides)} slides\n")

results = []
for i, path in enumerate(slides):
    print(f"[{i+1}/{len(slides)}]", end=' ')
    try:
        process_slide(path)
        results.append({'slide': os.path.basename(path), 'status': 'ok'})
    except Exception as e:
        print(f"  ERROR: {e}")
        results.append({'slide': os.path.basename(path), 'status': f'error: {e}'})

# save processing log
log_df = pd.DataFrame(results)
log_df.to_csv(os.path.join(PATCH_SAVE_DIR, 'patching_log.csv'), index=False)
print(f"\nDone. Log saved to {PATCH_SAVE_DIR}/patching_log.csv")

errors = log_df[log_df['status'] != 'ok']
if len(errors) > 0:
    print(f"\nERRORS ({len(errors)} slides):")
    print(errors.to_string())
else:
    print("All slides processed successfully.")