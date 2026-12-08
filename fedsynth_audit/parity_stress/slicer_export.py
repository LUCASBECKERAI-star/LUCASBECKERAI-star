"""Run inside 3D Slicer with the reviewed ModalityConverter extension installed.

No numerical Slicer parity has been established by writing this exporter.
See README for invocation. Source hashes are checked before running.
"""
from __future__ import annotations
import inspect
import json
import os
from pathlib import Path
import types
import numpy as np
from audit_common import (Recorder, UPSTREAM_COMMIT, input_files, require_binary_mask,
                          require_model, sha256)


def as_numpy(value):
    a = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    return np.asarray(a, dtype=np.float32)


class TraceTransform:
    def __init__(self, original, prefix, recorder):
        self.original, self.prefix, self.recorder = original, prefix, recorder

    def __call__(self, value):
        # Official Compose result is returned to the upstream runInference unchanged.
        # The second pass is an instrumented replay with the SAME original transforms.
        if self.prefix == "mri":
            self.recorder.save("mri_n4", as_numpy(value), "native_array_zyx")
        official = self.original(value.clone())
        traced = value.clone()
        labels = {"CenterSpatialCrop": "crop", "CustomResize": "resize", "PadToCube": "pad",
                  "MRINormalize": "normalized"}
        seen = []
        for transform in self.original.transforms:
            traced = transform(traced)
            cls = type(transform).__name__
            seen.append(cls)
            if cls in labels:
                self.recorder.save(f"{self.prefix}_{labels[cls]}", as_numpy(traced))
            elif cls != "EnsureChannelFirst":
                raise RuntimeError(f"Unexpected upstream transform {cls}; audit it before continuing")
        if not np.array_equal(as_numpy(traced), as_numpy(official)):
            raise RuntimeError("Instrumented replay differs from the original upstream Compose result")
        expected = ["EnsureChannelFirst", "CenterSpatialCrop", "CustomResize", "PadToCube"]
        if self.prefix == "mri":
            expected += ["MRINormalize"]
        if seen != expected:
            raise RuntimeError(f"Upstream transform sequence changed: {seen}")
        self.recorder.metadata[f"{self.prefix}_trace_matches_original_compose_exactly"] = True
        return official


class SliceCapture:
    """Delegates every real ONNX call and records the actual upstream plane order."""
    def __init__(self, session, recorder):
        self.session, self.recorder = session, recorder
        self.schedule = None
        self.count = 0
        self.planes = None

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, *args, **kwargs):
        if self.schedule is None:
            self.mask = np.load(self.recorder.path / "mask_pad.npy", allow_pickle=False)
            self.schedule = [(a, i) for a in range(3) for i in range(self.mask.shape[a])
                             if np.any(np.take(self.mask, i, axis=a) == 1)]
            self.planes = {f"plane{a}": np.zeros_like(self.mask, dtype=np.float32) for a in range(3)}
        if self.count >= len(self.schedule):
            raise RuntimeError("More ONNX calls than expected from exact-one mask activation")
        result = self.session.run(*args, **kwargs)
        axis, index = self.schedule[self.count]
        output = np.asarray(result[0], dtype=np.float32).squeeze()
        if output.shape != (256, 256):
            raise RuntimeError(f"Unexpected ONNX output shape: {output.shape}")
        dest = [slice(None)] * 3
        dest[axis] = index
        self.planes[f"plane{axis}"][tuple(dest)] = output
        self.count += 1
        return result

    def finish(self):
        if self.schedule is None or self.count != len(self.schedule):
            raise RuntimeError("Missing upstream ONNX calls")
        for name, array in self.planes.items():
            array[self.mask == 0] = -1024.0
            self.recorder.save(name, array)
        self.recorder.metadata["captured_onnx_calls"] = self.count
        self.recorder.metadata["slice_activation_counts"] = [sum(a == axis for a, _ in self.schedule)
                                                               for axis in range(3)]


def export_case(case_dir, model_path, out, threads=1):
    """Export one REAL input case. Call from Slicer's Python console.

    Only input files are read; this function creates its own scene nodes and
    never overwrites source volumes or the installed extension.
    """
    import slicer
    import vtk
    import onnxruntime as ort
    from ModalityConverterLib.ModelsImpl.FedSynthBrainLiModel import FedSynthBrainLiModel
    from ModalityConverterLib.ModelsImpl.FedSynthBrainBaseModel import FedSynthBrainBaseModel
    from ModalityConverterLib.ModelBase import BaseModel
    from ModalityConverterLib.Utils import customTransformsUtils

    case_dir, model_path, out = Path(case_dir), Path(model_path), Path(out)
    if threads < 1:
        raise ValueError("threads must be >=1")
    model_hash = require_model(model_path)
    expected = json.loads((Path(__file__).parent / "vendor/upstream_manifest.json").read_text())
    modules = {"FedSynthBrainBaseModel.py": inspect.getsourcefile(FedSynthBrainBaseModel),
               "FedSynthBrainLiModel.py": inspect.getsourcefile(FedSynthBrainLiModel),
               "ModelBase.py": inspect.getsourcefile(BaseModel),
               "customTransformsUtils.py": inspect.getsourcefile(customTransformsUtils)}
    hashes = {name: sha256(path) for name, path in modules.items()}
    if hashes != expected["files_sha256"]:
        raise RuntimeError(f"Installed upstream files differ from reviewed snapshot; do not silently substitute. Actual: {hashes}")
    rec = Recorder(out, {"case_id": case_dir.name, "implementation": "upstream_slicer_instrumented",
                         "inputs": input_files(case_dir), "model_sha256": model_hash,
                         "upstream_commit": UPSTREAM_COMMIT, "upstream_files_sha256": hashes,
                         "slicer_version": str(slicer.app.applicationVersion),
                         "slicer_revision": str(slicer.app.repositoryRevision),
                         "upstream_show_all_files": True,
                         "upstream_display_branch": "original default; avoids obsolete RemoveAllViewIDs call in False branch without patching upstream",
                         "model_space_geometry": "array-only; CopyOrientation is not accepted as native-space mapping",
                         "n4_threads_requested_via_environment": threads,
                         "n4_thread_count_verification": "not independently observed; use repeated Slicer exports",
                         "ort_intra_op_threads": threads, "ort_inter_op_threads": 1,
                         "claim_scope": "technical_trace_not_parity_adjudication"})
    mr_node = mask_node = output_node = None
    old_thread_env = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    try:
        mr_node = slicer.util.loadVolume(str(case_dir / "mr.nii.gz"))
        mask_node = slicer.util.loadVolume(str(case_dir / "mask.nii.gz"))
        if not mr_node or not mask_node:
            raise RuntimeError("Could not load real MRI and explicit mask")
        mr_matrix, mask_matrix = vtk.vtkMatrix4x4(), vtk.vtkMatrix4x4()
        mr_node.GetIJKToRASMatrix(mr_matrix)
        mask_node.GetIJKToRASMatrix(mask_matrix)
        mr_geo = np.array([[mr_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        ma_geo = np.array([[mask_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        mr_arr, mask_arr = slicer.util.arrayFromVolume(mr_node), slicer.util.arrayFromVolume(mask_node)
        if mr_arr.shape != mask_arr.shape or not np.allclose(mr_geo, ma_geo, rtol=0, atol=1e-5):
            raise ValueError("Explicit mask and MRI grid differ; align source inputs before the parity test")
        require_binary_mask(mask_arr)
        rec.metadata["native_ijk_to_ras"] = mr_geo.tolist()
        rec.save("mri_native", mr_arr, "native_array_zyx")
        rec.save("mask_native", mask_arr, "native_array_zyx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        capture = SliceCapture(session, rec)
        model = FedSynthBrainLiModel("fedsynthct_lietal_t1w_brain", "cpu")
        # Use the verified exact file and explicit CPU options, not an unverified model-cache download.
        model.model = capture
        original_get_transform = model.getPreprocessingTransform
        def traced_get_transform(_self, maxSize, backgroundValue, isMri=False):
            original = original_get_transform(maxSize, backgroundValue, isMri)
            return TraceTransform(original, "mri" if isMri else "mask", rec)
        model.getPreprocessingTransform = types.MethodType(traced_get_transform, model)
        output_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", f"Audit_sCT_{case_dir.name}")
        # Upstream preprocess calls the REAL Slicer N4 CLI; upstream runInference itself remains unchanged.
        result = model.runInference(inputVolume=mr_node, outputVolume=output_node, inputMask=mask_node, showAllFiles=True)
        capture.finish()
        official_fused = rec.save("median_fusion", as_numpy(result))
        reconstructed = np.median(np.stack([capture.planes[f"plane{a}"] for a in range(3)]), axis=0)
        reconstructed[capture.mask == 0] = -1024.0
        if not np.array_equal(official_fused, reconstructed):
            raise RuntimeError("Captured planes do not reproduce the actual upstream median exactly")
        rec.metadata["captured_planes_reproduce_actual_upstream_median_exactly"] = True
        ranges = np.ptp(np.stack([capture.planes[f"plane{a}"] for a in range(3)]), axis=0)
        ranges[capture.mask == 0] = 0
        rec.save("crossplane_range", ranges)
        rec.flush("complete_trace_no_parity_claim")
    finally:
        if old_thread_env is None:
            os.environ.pop("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", None)
        else:
            os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = old_thread_env
        # Remove only our explicitly owned nodes. Do not remove arbitrary nodes
        # added during processEvents; those might belong to the user.
        # The extension's auxiliary N4 node can remain in this dedicated audit session.
        for node in (output_node, mask_node, mr_node):
            if node is not None and node.GetScene() is slicer.mrmlScene:
                slicer.mrmlScene.RemoveNode(node)
    return str(out / "manifest.json")
