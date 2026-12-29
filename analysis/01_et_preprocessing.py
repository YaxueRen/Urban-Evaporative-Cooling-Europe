"""ET preprocessing, June–August 2018.
Inputs: extracted ETA and QA_PIXEL GeoTIFFs, master tile index, city masks,
and FUA lookup. Outputs: seasonal pixel-level ET and observation counts.
Run with a fresh output directory for a new input dataset. Resume only with
unchanged inputs and masks. Local pairing does not verify archive completeness.
Coverage is the average-resampled binary validity mask; at source raster
edges it may not represent the fraction of the entire target pixel.
"""
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("ET_DATA_ROOT", Path(__file__).resolve().parents[1] / "input_data")).expanduser().resolve()

import re
import glob
import math
import time
import json
import shutil
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.warp import reproject, Resampling, transform_bounds
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = str(DATA_ROOT / 'data/ET/landsat')
MASTER_DIR = os.path.join(ROOT_DIR, 'processing', 'master_grid')
TILE_INDEX_FILE = os.path.join(MASTER_DIR, 'master_tile_index_nonempty.csv')
ET_TIF_DIR = DATA_ROOT / 'data/ET/landsat/tif'
CITY_MASK_DIR = os.path.join(MASTER_DIR, 'city_masks')
FUA_LOOKUP_FILE = os.path.join(MASTER_DIR, 'fua_lookup.csv')
V2_ROOT = os.path.join(MASTER_DIR, 'ET_L8_review')
ACCUM_DIR = os.path.join(V2_ROOT, 'ET_accumulators')
CHECKPOINT_DIR = os.path.join(V2_ROOT, 'date_checkpoints')
RUN_LOG = os.path.join(V2_ROOT, 'ET_pixel_v2_processing_log.csv')
TEMP_ROOT = os.path.join(ROOT_DIR, 'processing_temp', 'ET_L8_review')
DATE_TEMP_ROOT = os.path.join(TEMP_ROOT, 'dates')
OUTPUT_ROOT = os.path.join(MASTER_DIR, 'ET_summer_2018_L8_review')
PARQUET_DIR = os.path.join(OUTPUT_ROOT, 'parquet')
TILE_QC_FILE = os.path.join(OUTPUT_ROOT, 'ET_pixel_v2_tile_QC.csv')
GLOBAL_QC_FILE = os.path.join(OUTPUT_ROOT, 'ET_pixel_v2_global_QC.json')
for folder in [V2_ROOT, ACCUM_DIR, CHECKPOINT_DIR, TEMP_ROOT, DATE_TEMP_ROOT,
               OUTPUT_ROOT, PARQUET_DIR]:
    os.makedirs(folder, exist_ok=True)

MASTER_CRS = 'EPSG:3035'
CELL_SIZE = 30.0
TILE_CELLS = 2048
MIN_ET_COVERAGE = 0.5
OUT_NODATA = -9999.0
SOURCE_MARGIN_PIXELS = 3
GDAL_THREADS = 2
CHUNK_SIZE = 500000
ACCUM_DTYPE = np.dtype([('sum','<f4'),('sum_sq','<f4'),('n','u1'),('n_jun','u1'),('n_jul','u1'),('n_aug','u1')], align=False)

tiles = pd.read_csv(TILE_INDEX_FILE)
tiles['tile_id'] = tiles['tile_id'].astype(str).str.strip()
if tiles.empty or tiles['tile_id'].duplicated().any():
    raise RuntimeError('Empty or duplicate master tile index.')
tile_ids_arr = tiles['tile_id'].astype(str).to_numpy()
tile_left_arr = tiles['left'].astype(float).to_numpy()
tile_bottom_arr = tiles['bottom'].astype(float).to_numpy()
tile_right_arr = tiles['right'].astype(float).to_numpy()
tile_top_arr = tiles['top'].astype(float).to_numpy()
tile_info = {str(r.tile_id): {'tile_x': int(r.tile_x), 'tile_y': int(r.tile_y),
    'left': float(r.left), 'bottom': float(r.bottom), 'right': float(r.right), 'top': float(r.top)}
    for r in tiles.itertuples(index=False)}

lookup = pd.read_csv(FUA_LOOKUP_FILE, dtype={'fua_code': str})
lookup['city_id'] = lookup['city_id'].astype(np.uint16)
lookup['fua_code'] = lookup['fua_code'].astype(str).str.strip()
if lookup['city_id'].duplicated().any() or lookup['fua_code'].isin(['', 'nan']).any():
    raise RuntimeError('Invalid FUA lookup.')
city_to_fua = dict(zip(lookup['city_id'], lookup['fua_code']))

def index_band(folder, band):
    files = {}
    suffix = f"_{band}.TIF"
    for path in folder.rglob("*"):
        name = path.name.upper()
        if not path.is_file() or not name.endswith(suffix):
            continue
        pid = name[:-len(suffix)]
        fields = pid.split("_")
        if len(fields) < 4 or fields[0] != "LC08" or not fields[3].startswith(("201806","201807","201808")):
            continue
        if pid in files:
            raise RuntimeError(f"Duplicate {band} files for {pid}")
        files[pid] = str(path)
    return files

# Discover local Landsat 8 ET products and check band pairing.
eta = index_band(ET_TIF_DIR, "ETA")
qa = index_band(ET_TIF_DIR, "QA_PIXEL")
print(f"Local ETA scenes: {len(eta)}; QA_PIXEL scenes: {len(qa)}")
if not eta:
    raise RuntimeError(f"No Landsat 8 ETA files found in {ET_TIF_DIR}")
missing_qa = sorted(eta.keys() - qa.keys())
if missing_qa:
    raise RuntimeError(f"Missing QA_PIXEL for {len(missing_qa)} scenes: {missing_qa[:10]}")
print(f"Unpaired QA_PIXEL files (not used): {len(qa.keys() - eta.keys())}")
files_by_product = {pid: {"ETA": p, "QA_PIXEL": qa[pid]} for pid, p in eta.items()}
# Validate the readability and spatial alignment of each local pair.
for pid, bands in files_by_product.items():
    with rasterio.open(bands["ETA"]) as e, rasterio.open(bands["QA_PIXEL"]) as q:
        if e.crs is None or (e.crs, e.transform, e.shape) != (q.crs, q.transform, q.shape):
            raise RuntimeError(f"{pid}: ETA and QA_PIXEL grids differ or CRS is missing.")
manifest = pd.DataFrame({"product_id": sorted(eta)})
manifest["acquisition_date"] = pd.to_datetime(manifest["product_id"].str.split("_").str[3], format="%Y%m%d")
manifest = manifest.sort_values(["acquisition_date","product_id"]).reset_index(drop=True)

ACCUM_RE = re.compile('^(TX-?\\d+_TY-?\\d+)__(\\d{8})\\.npy$')
def find_current_accumulators():
    current = {}
    for path in glob.glob(os.path.join(ACCUM_DIR, '*.npy')):
        m = ACCUM_RE.match(os.path.basename(path))
        if not m: continue
        tid, code = m.group(1), int(m.group(2))
        old = current.get(tid)
        if old is None or code > old['date_code']:
            current[tid] = {'date_code': code, 'path': path}
    return current
current_accum = find_current_accumulators()

n_active_by_tile = {}
for tile in tiles.itertuples(index=False):
    tid = str(tile.tile_id)
    mask_file = os.path.join(CITY_MASK_DIR, f'{tid}_CITYID.tif')
    if not os.path.exists(mask_file):
        raise RuntimeError(f'Missing study mask: {mask_file}')
    with rasterio.open(mask_file) as src:
        if src.crs is None or src.crs.to_epsg() != 3035:
            raise RuntimeError(f'{tid}: wrong mask CRS.')
        if src.width != TILE_CELLS or src.height != TILE_CELLS:
            raise RuntimeError(f'{tid}: wrong mask dimensions.')
        if src.res != (CELL_SIZE, CELL_SIZE):
            raise RuntimeError(f'{tid}: wrong mask resolution.')
        expected = rasterio.transform.from_origin(tile.left, tile.top, CELL_SIZE, CELL_SIZE)
        if not src.transform.almost_equals(expected):
            raise RuntimeError(f'{tid}: mask transform differs from master grid.')
        mask = src.read(1)
        if src.nodata is not None and src.nodata > 0 and np.any(mask == src.nodata):
            raise RuntimeError(f'{tid}: positive mask NoData conflicts with city IDs.')
        n_active = int((mask > 0).sum())
    if n_active == 0:
        raise RuntimeError(f'{tid}: zero study-area cells.')
    n_active_by_tile[tid] = n_active
    if tid not in current_accum:
        out = os.path.join(ACCUM_DIR, f'{tid}__00000000.npy')
        arr = np.zeros(n_active, dtype=ACCUM_DTYPE)
        tmp = out + '.tmp.npy'
        np.save(tmp, arr, allow_pickle=False)
        os.replace(tmp, out)
        current_accum[tid] = {'date_code': 0, 'path': out}
    else:
        arr = np.load(current_accum[tid]['path'], mmap_mode='r', allow_pickle=False)
        if arr.dtype != ACCUM_DTYPE or len(arr) != n_active:
            raise RuntimeError(f'{tid}: V2 accumulator does not match study mask.')
        del arr

def bit_is_set(a, bit):
    return ((a.astype(np.uint16, copy=False) >> bit) & 1).astype(bool)

def candidate_tiles(src):
    if src.crs is None: raise RuntimeError('Source raster has no CRS.')
    b = transform_bounds(src.crs, MASTER_CRS, src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top, densify_pts=21)
    ov = (tile_right_arr > b[0]) & (tile_left_arr < b[2]) & (tile_top_arr > b[1]) & (tile_bottom_arr < b[3])
    return [str(tile_ids_arr[i]) for i in np.flatnonzero(ov)]

def source_window(src, tile):
    b = transform_bounds(MASTER_CRS, src.crs, tile['left'], tile['bottom'], tile['right'], tile['top'], densify_pts=21)
    w = from_bounds(*b, transform=src.transform)
    c0 = max(0, math.floor(w.col_off) - SOURCE_MARGIN_PIXELS)
    r0 = max(0, math.floor(w.row_off) - SOURCE_MARGIN_PIXELS)
    c1 = min(src.width, math.ceil(w.col_off + w.width) + SOURCE_MARGIN_PIXELS)
    r1 = min(src.height, math.ceil(w.row_off + w.height) + SOURCE_MARGIN_PIXELS)
    return None if c1 <= c0 or r1 <= r0 else Window(c0, r0, c1 - c0, r1 - r0)

def tile_transform(tile):
    return rasterio.transform.from_origin(tile['left'], tile['top'], CELL_SIZE, CELL_SIZE)

def date_temp_paths(date_dir, tid):
    return (os.path.join(date_dir, f'{tid}__sum.npy'), os.path.join(date_dir, f'{tid}__count.npy'))

def open_or_create_date_arrays(date_dir, tid):
    n = n_active_by_tile[tid]
    sp, cp = date_temp_paths(date_dir, tid)
    if os.path.exists(sp):
        s = np.lib.format.open_memmap(sp, mode='r+')
    else:
        s = np.lib.format.open_memmap(sp, mode='w+', dtype=np.float32, shape=(n,))
        s[:] = 0
        s.flush()
    if os.path.exists(cp):
        c = np.lib.format.open_memmap(cp, mode='r+')
    else:
        c = np.lib.format.open_memmap(cp, mode='w+', dtype=np.uint8, shape=(n,))
        c[:] = 0
        c.flush()
    return s, c

def process_scene(product_id, date, date_dir):
    code = int(date.strftime('%Y%m%d'))
    cand, accepted_total = [], 0
    f = files_by_product[product_id]
    with rasterio.open(f['ETA']) as eta_src, rasterio.open(f['QA_PIXEL']) as qa_src:
        if eta_src.crs is None: raise RuntimeError(f'{product_id}: ETA has no CRS.')
        if eta_src.crs != qa_src.crs or eta_src.transform != qa_src.transform or eta_src.width != qa_src.width or eta_src.height != qa_src.height:
            raise RuntimeError(f'{product_id}: ETA and QA_PIXEL grids differ.')
        cand = candidate_tiles(eta_src)
        for tid in cand:
            if current_accum[tid]['date_code'] >= code:
                continue
            tile = tile_info[tid]
            w = source_window(eta_src, tile)
            if w is None:
                continue
            eta_raw = eta_src.read(1, window=w)
            qa_raw = qa_src.read(1, window=w)
            src_transform = eta_src.window_transform(w)
            valid_eta = np.ones(eta_raw.shape, bool) if eta_src.nodata is None else eta_raw != eta_src.nodata
            # Exclude fill, dilated cloud, cirrus, cloud, shadow and snow.
            bad = np.zeros(qa_raw.shape, dtype=bool)
            for bit in range(6):
                bad |= bit_is_set(qa_raw, bit)
            native_valid = valid_eta & ~bad
            src_eta = np.full(eta_raw.shape, OUT_NODATA, np.float32)
            src_eta[native_valid] = eta_raw[native_valid].astype(np.float32) * 0.001
            src_cov = native_valid.astype(np.float32)
            dst_eta = np.full((TILE_CELLS, TILE_CELLS), OUT_NODATA, np.float32)
            dst_cov = np.zeros((TILE_CELLS, TILE_CELLS), np.float32)
            tt = tile_transform(tile)
            reproject(src_eta, dst_eta, src_transform=src_transform, src_crs=eta_src.crs, src_nodata=OUT_NODATA,
                      dst_transform=tt, dst_crs=MASTER_CRS, dst_nodata=OUT_NODATA, resampling=Resampling.average, num_threads=GDAL_THREADS, init_dest_nodata=True)
            reproject(src_cov, dst_cov, src_transform=src_transform, src_crs=eta_src.crs, dst_transform=tt,
                      dst_crs=MASTER_CRS, resampling=Resampling.average, num_threads=GDAL_THREADS, init_dest_nodata=True)
            with rasterio.open(os.path.join(CITY_MASK_DIR, f'{tid}_CITYID.tif')) as ms:
                active_flat = (ms.read(1) > 0).ravel()
            if int(active_flat.sum()) != n_active_by_tile[tid]:
                raise RuntimeError(f'{tid}: study mask cell count changed.')
            et_s = dst_eta.ravel()[active_flat]
            cov_s = dst_cov.ravel()[active_flat]
            acc = (et_s != OUT_NODATA) & np.isfinite(et_s) & (cov_s >= MIN_ET_COVERAGE)
            n_acc = int(acc.sum())
            if n_acc > 0:
                ds, dc = open_or_create_date_arrays(date_dir, tid)
                ds[acc] += et_s[acc]
                dc[acc] += 1
                ds.flush()
                dc.flush()
                del ds, dc
            accepted_total += n_acc
            del eta_raw, qa_raw, valid_eta, bad, native_valid, src_eta, src_cov, dst_eta, dst_cov, active_flat, et_s, cov_s, acc
    return {'candidate_tiles': cand, 'accepted_total': accepted_total}

def commit_tile_date(tid, date, date_dir):
    code = int(date.strftime('%Y%m%d'))
    cur = current_accum[tid]
    if cur['date_code'] >= code: return {'status': 'already_committed', 'n_valid': 0}
    old = np.load(cur['path'], allow_pickle=False)
    if old.dtype != ACCUM_DTYPE or len(old) != n_active_by_tile[tid]:
        raise RuntimeError(f'{tid}: accumulator mismatch.')
    new = old.copy()
    n_valid = 0
    sp, cp = date_temp_paths(date_dir, tid)
    if os.path.exists(sp) and os.path.exists(cp):
        ds = np.load(sp, mmap_mode='r', allow_pickle=False)
        dc = np.load(cp, mmap_mode='r', allow_pickle=False)
        valid = dc > 0
        n_valid = int(valid.sum())
        if n_valid > 0:
            dm = (ds[valid] / dc[valid]).astype(np.float32)
            new['sum'][valid] += dm
            new['sum_sq'][valid] += dm * dm
            new['n'][valid] += 1
            if date.month == 6: new['n_jun'][valid] += 1
            elif date.month == 7: new['n_jul'][valid] += 1
            elif date.month == 8: new['n_aug'][valid] += 1
            del dm
        del ds, dc, valid
    new_path = os.path.join(ACCUM_DIR, f'{tid}__{code:08d}.npy')
    tmp = new_path + '.tmp.npy'
    np.save(tmp, new, allow_pickle=False)
    os.replace(tmp, new_path)
    for p in glob.glob(os.path.join(ACCUM_DIR, f'{tid}__*.npy')):
        if os.path.abspath(p) != os.path.abspath(new_path):
            try: os.remove(p)
            except OSError: pass
    current_accum[tid] = {'date_code': code, 'path': new_path}
    del old, new
    return {'status': 'committed', 'n_valid': n_valid}

def checkpoint_path(date): return os.path.join(CHECKPOINT_DIR, date.strftime('%Y%m%d') + '.done.json')
def write_checkpoint(date, summary):
    out = checkpoint_path(date)
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh: json.dump(summary, fh, indent=2)
    os.replace(tmp, out)

dates = sorted(manifest['acquisition_date'].drop_duplicates())
print(f'Available acquisition dates: {len(dates)}')
manifest.to_csv(os.path.join(OUTPUT_ROOT, 'local_scene_inventory.csv'), index=False)
for di, date in enumerate(dates, start=1):
    date = pd.Timestamp(date)
    ck = checkpoint_path(date)
    print(f"DATE [{di}/{len(dates)}] {date.strftime('%Y-%m-%d')}")
    if os.path.exists(ck):
        print('Checkpoint exists; skipping.')
        continue
    date_scenes = manifest.loc[manifest['acquisition_date'] == date, 'product_id'].astype(str).tolist()
    date_dir = os.path.join(DATE_TEMP_ROOT, date.strftime('%Y%m%d'))
    shutil.rmtree(date_dir, ignore_errors=True)
    os.makedirs(date_dir, exist_ok=True)
    t0 = time.time()
    cand_tiles = set()
    acc_total = 0
    scenes_done = 0
    for pid in date_scenes:
        res = process_scene(pid, date, date_dir)
        cand_tiles.update(res['candidate_tiles'])
        acc_total += int(res['accepted_total'])
        scenes_done += 1
    pending = [t for t in sorted(cand_tiles) if current_accum[t]['date_code'] < int(date.strftime('%Y%m%d'))]
    committed = 0
    valid_total = 0
    for tid in pending:
        r = commit_tile_date(tid, date, date_dir)
        if r['status'] == 'committed': committed += 1
        valid_total += int(r['n_valid'])
    shutil.rmtree(date_dir, ignore_errors=True)
    summary = {'date': date.strftime('%Y-%m-%d'), 'scenes_processed': scenes_done, 'candidate_tiles': len(cand_tiles),
               'tiles_committed': committed, 'date_valid_cells': valid_total, 'scene_tile_accepted_cells': acc_total,
               'elapsed_minutes': (time.time() - t0) / 60.0}
    write_checkpoint(date, summary)
    pd.DataFrame([{'timestamp': pd.Timestamp.now(), **summary}]).to_csv(RUN_LOG, mode='a', header=not os.path.exists(RUN_LOG), index=False, encoding='utf-8-sig')

# Seasonal statistics and pixel-level Parquet export
if any(not os.path.exists(checkpoint_path(pd.Timestamp(d))) for d in dates):
    raise RuntimeError('Daily processing is incomplete.')
accumulator_lookup = {}
for path in glob.glob(os.path.join(ACCUM_DIR, '*.npy')):
    m = ACCUM_RE.match(os.path.basename(path))
    if not m: continue
    tid, code = m.group(1), int(m.group(2))
    old = accumulator_lookup.get(tid)
    if old is None or code > old['date_code']: accumulator_lookup[tid] = {'path': path, 'date_code': code}
missing_tiles = sorted(set(tiles['tile_id']) - set(accumulator_lookup))
if missing_tiles:
    raise RuntimeError(f'Missing accumulators for {len(missing_tiles)} tiles: {missing_tiles[:20]}')

tile_records = []
total_rows = 0
for tile in tiles.itertuples(index=False):
    tid = str(tile.tile_id)
    tx = int(tile.tile_x)
    ty = int(tile.tile_y)
    info = accumulator_lookup[tid]
    with rasterio.open(os.path.join(CITY_MASK_DIR, f'{tid}_CITYID.tif')) as ms:
        city_id = ms.read(1)
    active = city_id > 0
    active_idx = np.flatnonzero(active.ravel())
    n_active = len(active_idx)
    accum = np.load(info['path'], mmap_mode='r', allow_pickle=False)
    if accum.dtype != ACCUM_DTYPE or len(accum) != n_active:
        raise RuntimeError(f'{tid}: accumulator mismatch.')
    n = np.asarray(accum['n'])
    n_jun = np.asarray(accum['n_jun'])
    n_jul = np.asarray(accum['n_jul'])
    n_aug = np.asarray(accum['n_aug'])
    if int(n.max()) > len(dates):
        raise RuntimeError(f'{tid}: observation count exceeds available dates.')
    if int((n_jun.astype(np.uint16) + n_jul.astype(np.uint16) + n_aug.astype(np.uint16) != n.astype(np.uint16)).sum()) > 0:
        raise RuntimeError(f'{tid}: monthly counts do not equal n_ET.')
    mean_s = np.full(n_active, np.nan, np.float32)
    sd_s = np.full(n_active, np.nan, np.float32)
    vm = n > 0
    if vm.any():
        s64 = accum['sum'][vm].astype(np.float64)
        n64 = n[vm].astype(np.float64)
        mean_s[vm] = (s64 / n64).astype(np.float32)
        del s64, n64
    vs = n > 1
    if vs.any():
        s64 = accum['sum'][vs].astype(np.float64)
        ss64 = accum['sum_sq'][vs].astype(np.float64)
        n64 = n[vs].astype(np.float64)
        num = ss64 - s64 * s64 / n64
        if float(num.min()) < -0.1: raise RuntimeError(f'{tid}: strongly negative variance numerator.')
        num = np.maximum(num, 0.0)
        sd_s[vs] = np.sqrt(num / (n64 - 1.0)).astype(np.float32)
        del s64, ss64, n64, num
    valid = np.isfinite(mean_s)
    n_final = int(valid.sum())
    if n_final > 3:
        idx = active_idx[valid]
        rows = (idx // TILE_CELLS).astype(np.int32)
        cols = (idx % TILE_CELLS).astype(np.int32)
        grid_x = (tx * TILE_CELLS + cols).astype(np.int32)
        grid_y = ((ty + 1) * TILE_CELLS - 1 - rows).astype(np.int32)
        city_vals = city_id.ravel()[idx].astype(np.uint16)
        fua_vals = np.array([city_to_fua[int(c)] for c in city_vals], dtype=object)
        table = pa.table({
            'grid_x': pa.array(grid_x, type=pa.int32()),
            'grid_y': pa.array(grid_y, type=pa.int32()),
            'city_id': pa.array(city_vals, type=pa.uint16()),
            'fua_code': pa.array(fua_vals, type=pa.string()),
            'ET': pa.array(mean_s[valid].astype(np.float32), type=pa.float32()),
            'ET_SD': pa.array(sd_s[valid].astype(np.float32), type=pa.float32()),
            'n_ET': pa.array(n[valid].astype(np.uint8), type=pa.uint8()),
            'n_ET_Jun': pa.array(n_jun[valid].astype(np.uint8), type=pa.uint8()),
            'n_ET_Jul': pa.array(n_jul[valid].astype(np.uint8), type=pa.uint8()),
            'n_ET_Aug': pa.array(n_aug[valid].astype(np.uint8), type=pa.uint8()),
        })
    else:
        table = pa.table({
            'grid_x': pa.array([], type=pa.int32()), 'grid_y': pa.array([], type=pa.int32()),
            'city_id': pa.array([], type=pa.uint16()), 'fua_code': pa.array([], type=pa.string()),
            'ET': pa.array([], type=pa.float32()), 'ET_SD': pa.array([], type=pa.float32()),
            'n_ET': pa.array([], type=pa.uint8()), 'n_ET_Jun': pa.array([], type=pa.uint8()),
            'n_ET_Jul': pa.array([], type=pa.uint8()), 'n_ET_Aug': pa.array([], type=pa.uint8()),
        })
    out_path = os.path.join(PARQUET_DIR, f'{tid}.parquet')
    tmp = out_path + '.tmp'
    pq.write_table(table, tmp, compression='zstd', use_dictionary=['fua_code'], row_group_size=CHUNK_SIZE)
    os.replace(tmp, out_path)
    total_rows += n_final
    tile_records.append({'tile_id': tid, 'active_cells': n_active, 'rows': n_final, 'ET_valid_fraction': n_final / n_active})
    del accum, n, n_jun, n_jul, n_aug, mean_s, sd_s, table

pd.DataFrame(tile_records).to_csv(TILE_QC_FILE, index=False, encoding='utf-8-sig')
with open(GLOBAL_QC_FILE, 'w', encoding='utf-8') as f:
    json.dump({'parquet_files': len(tile_records), 'total_rows': int(total_rows)}, f, indent=2)
