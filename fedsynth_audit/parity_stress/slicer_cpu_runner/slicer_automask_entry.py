"""Executed by REAL Slicer --python-script; never by a plain Python interpreter."""
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import traceback


def run():
    import slicer
    import numpy as np
    import torch
    import monai
    import onnxruntime as ort
    import SimpleITK as sitk
    import vtk
    config = json.loads(Path(os.environ["FEDSYNTH_SLICER_CONFIG"]).read_text())
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    root = Path(config["out"])
    sys.path.insert(0, config["harness_root"])
    sys.path.insert(0, str(Path(config["extension_root"])/"ModalityConverter"))
    from audit_common import sha256, write_json
    assert hasattr(slicer, "mrmlScene") and slicer.app is not None, "Missing real Slicer application context"
    # Original upstream always calls resetSliceViews. Keep a real main window
    # inside Xvfb; --no-main-window leaves its required layout manager absent.
    assert slicer.util.mainWindow() is not None, "Original extension requires a real main window inside Xvfb"
    assert slicer.app.layoutManager() is not None, "Original extension requires Slicer's real layout manager"
    slicer.util.resetSliceViews()
    assert str(slicer.app.applicationVersion) == "5.10.0", slicer.app.applicationVersion
    # Download revision 34045 corresponds to this release Git commit. The real
    # app exposes its abbreviated Git SHA, not the download site's numeric ID.
    assert str(slicer.app.repositoryRevision) == "a2b6d08", slicer.app.repositoryRevision
    assert sys.version_info[:3] == (3, 12, 10), sys.version
    assert np.__version__ == "2.0.2", np.__version__
    assert torch.__version__ == "2.5.1+cpu", torch.__version__
    assert monai.__version__ == "1.5.1", monai.__version__
    assert ort.__version__ == "1.20.1", ort.__version__
    assert hasattr(slicer.modules, "n4itkbiasfieldcorrection"), "Actual Slicer N4 CLI unavailable"
    assert hasattr(slicer.modules, "brainsroiauto"), "Actual BRAINSROIAuto CLI unavailable"
    from ModalityConverterLib.ModelsImpl.FedSynthBrainLiModel import FedSynthBrainLiModel
    from ModalityConverterLib.ModelsImpl.FedSynthBrainBaseModel import FedSynthBrainBaseModel
    from ModalityConverterLib.ModelBase import BaseModel
    from ModalityConverterLib.Utils import customTransformsUtils
    expected = json.loads((Path(config["harness_root"])/"vendor/upstream_manifest.json").read_text())["files_sha256"]
    source_paths = {"FedSynthBrainLiModel.py": inspect.getsourcefile(FedSynthBrainLiModel),
                    "FedSynthBrainBaseModel.py": inspect.getsourcefile(FedSynthBrainBaseModel),
                    "ModelBase.py": inspect.getsourcefile(BaseModel),
                    "customTransformsUtils.py": inspect.getsourcefile(customTransformsUtils)}
    actual = {name: sha256(path) for name, path in source_paths.items()}
    assert actual == expected, "Installed extension source hashes changed"
    versions = {"slicer": str(slicer.app.applicationVersion), "slicer_revision": str(slicer.app.repositoryRevision),
                "slicer_download_revision": "34045", "slicer_release_commit": "a2b6d082be04274a849884fbb1e85634a9df90fb",
                "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                "monai": monai.__version__, "onnxruntime": ort.__version__,
                "simpleitk": sitk.Version_VersionString(), "vtk": vtk.vtkVersion.GetVTKVersion(),
                "source_files_sha256": actual, "ort_available_providers": ort.get_available_providers(),
                "torch_intra_op_threads": torch.get_num_threads(), "torch_inter_op_threads": torch.get_num_interop_threads(),
                "real_main_window_and_layout_manager_present": True,
                "itk_threads_requested_environment": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"),
                "actual_n4_cli_threads_independently_observed": False,
                "brainsroiauto_threads_original_explicit_parameter": 4,
                "experiment": "AMENDMENT_04_exploratory_original_inputMask_None"}
    write_json(root/"actual_versions.json", versions)
    # These tiny arrays only probe package ABI/transform interoperability.
    t = torch.from_numpy(np.arange(257*10*9, dtype=np.float32).reshape(257, 10, 9))
    model = FedSynthBrainLiModel("fedsynthct_lietal_t1w_brain", "cpu")
    transformed = model.getPreprocessingTransform(256, backgroundValue=0.0, isMri=True)(t)
    assert tuple(transformed.shape) == (1, 256, 256, 256)
    assert bool(torch.isfinite(transformed).all())
    if config["preflight"]:
        # Genuine Slicer CLI probe on a SMALL SYNTHETIC ARRAY. Not an imaging-study case.
        zz, yy, xx = np.mgrid[-1:1:24j, -1:1:24j, -1:1:24j]
        mask_array = ((zz*zz+yy*yy+xx*xx) < 0.7).astype(np.uint8)
        mri_array = (100 + 10*xx + 20*yy*yy).astype(np.float32)
        mr = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "SoftwareProbeMRI")
        mask = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "SoftwareProbeMask")
        out = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "SoftwareProbeN4")
        slicer.util.updateVolumeFromArray(mr, mri_array)
        slicer.util.updateVolumeFromArray(mask, mask_array)
        parameters = {"inputImageName": mr.GetID(), "maskImageName": mask.GetID(), "outputImageName": out.GetID(),
                      "shrinkFactor": 2, "numberOfIterations": [2, 2, 2], "convergenceThreshold": 0.00001, "bsplineOrder": 3}
        cli = slicer.cli.run(slicer.modules.n4itkbiasfieldcorrection, None, parameters, wait_for_completion=True)
        if cli.GetStatus() & cli.ErrorsMask: raise RuntimeError(cli.GetErrorText())
        result = slicer.util.arrayFromVolume(out)
        assert result.shape == mri_array.shape and np.isfinite(result).all()
        # Exercise the original extension's display helpers before a real case.
        slicer.util.setSliceViewerLayers(background=out, foreground=mr)
        slicer.util.resetSliceViews()
        write_json(root/"n4_software_probe.json", {"cli_status": cli.GetStatusString(), "parameters": parameters,
                   "shape": list(result.shape), "all_finite": True, "synthetic_software_probe_only": True,
                   "not_a_study_case": True, "real_layout_and_display_helpers_exercised": True})
        status = "REAL_SLICER_APP_PREFLIGHT_PASSED_NO_PATIENT_RESULTS"
    else:
        from slicer_automask_export import export_case
        export_case(config["case_dir"], config["model"], root/"trace", threads=config["threads"])
        status = "REAL_SLICER_AUTOMASK_EXPLORATORY_TRACE_COMPLETE"
    write_json(root/"application_result.json", {"success": True, "status": status,
                "real_application": True, "preflight_only": config["preflight"], "actual_versions": versions})
    slicer.app.exit(0)


try:
    run()
except BaseException:
    text = traceback.format_exc()
    print(text, flush=True)
    try:
        import slicer
        config = json.loads(Path(os.environ["FEDSYNTH_SLICER_CONFIG"]).read_text())
        (Path(config["out"])/"application_result.json").write_text(json.dumps({"success": False, "error": text}, indent=2)+"\n")
        slicer.app.exit(1)
    except Exception:
        raise
