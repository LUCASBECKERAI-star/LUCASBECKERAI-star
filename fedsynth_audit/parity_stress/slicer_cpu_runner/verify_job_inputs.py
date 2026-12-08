#!/usr/bin/env python3
"""Verify already-restored public inputs and the released model before Slicer.

Pins below were observed in the complete restoration receipt from GitHub run
48038771192. This checks exact bytes; it does not infer a clinical population.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda"
PINS = {
    "1BA001/ct.nii.gz": (7360263, "ee3e37675aed9853ada2945f671e624e2666da4ab3216841d63e33c50b62a1c1"),
    "1BA001/mask.nii.gz": (102644, "82bed780afcc06c6642a92c5c706aa66cc7f8f64c2139d4f63f02840bd979b6c"),
    "1BA001/mr.nii.gz": (16966366, "b0c767a39f41270ca81a314ae8e17a398b6898183f127560b9d220b2e77f8359"),
    "1BB002/ct.nii.gz": (10401542, "b61ebef66b969cc196cf96011ce3f000e4fa1adef78eb77b64f4eb74b1a59448"),
    "1BB002/mask.nii.gz": (86726, "46398320e34ab11af4ad514de45c1942006ad64d12dac3d69b283f2cb310d823"),
    "1BB002/mr.nii.gz": (7463638, "94fc9a723610b6585ced90939dd2020f6afe6ba1dd9cfb1078ac0230be0e61df"),
    "1BC001/ct.nii.gz": (6745979, "5fea4f3afc180d2f588563a547270324231afe4e7b859cf95584a841844fd18b"),
    "1BC001/mask.nii.gz": (101367, "941cb1925445c83a9432223fb754653919eb8ab6c32ed1be74e4f67dbd5b406d"),
    "1BC001/mr.nii.gz": (6271471, "9f9fc7b01bd30537b1e7626a670c299dd610d470a1a78edf914c613b267c116e"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()


def verify(originals, model_dir):
    originals, model_dir = Path(originals), Path(model_dir)
    status_path = originals/"restoration_status.json"
    receipt = json.loads(status_path.read_text())
    if receipt.get("restoration_status") != "complete" or str(receipt.get("run_id")) != "48038771192":
        raise ValueError("Wrong or incomplete input restoration receipt")
    if not receipt.get("archive_member_crc_verified_before_each_file_write"):
        raise ValueError("Missing observed archive-member CRC verification")
    present = {p.relative_to(originals).as_posix() for p in originals.glob('*/*.nii.gz')}
    if present != set(PINS): raise ValueError("Unexpected input file inventory")
    records = {row['path']: row for row in receipt['files']}
    verified = []
    for relative, (size, expected_hash) in PINS.items():
        p = originals/relative
        actual = sha256(p)
        if p.stat().st_size != size or actual != expected_hash:
            raise ValueError(f"Pinned input bytes differ: {relative}")
        if records.get(relative, {}).get('sha256') != actual:
            raise ValueError(f"Restoration receipt differs: {relative}")
        verified.append({'path': relative, 'bytes': size, 'sha256': actual})
    model = model_dir/'fedsynthct_lietal_t1w_brain.onnx'
    if model.stat().st_size != 101803812 or sha256(model) != MODEL_SHA256:
        raise ValueError("Released checkpoint hash/size mismatch")
    return {'status': 'ALL_NINE_ORIGINAL_INPUTS_AND_RELEASED_MODEL_HASH_VERIFIED',
            'inputs_source_run_id': '48038771192', 'model_source_run_id': '48037436019',
            'restoration_receipt_sha256': sha256(status_path), 'files': verified,
            'model_sha256': MODEL_SHA256, 'model_bytes': model.stat().st_size,
            'inference_performed_by_this_check': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--originals', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists(): ap.error('Refusing to overwrite an existing receipt')
    result = verify(args.originals, args.model_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(result['status'])


if __name__ == '__main__': main()
