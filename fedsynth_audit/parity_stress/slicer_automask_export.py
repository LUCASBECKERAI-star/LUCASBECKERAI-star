"""Separate exploratory original inputMask=None branch in the REAL Slicer app.

No installed upstream source is patched. CLI instrumentation delegates actual
BRAINSROIAuto and N4 calls unchanged and captures their actual results. The
supplied SynthRAD mask is saved only as evaluation provenance and is never
passed to the automatic-mask inference branch.
"""
from __future__ import annotations
import inspect
import json
import os
from pathlib import Path
import types
import numpy as np
from audit_common import Recorder, UPSTREAM_COMMIT, input_files, require_binary_mask, require_model, sha256
from slicer_export import SliceCapture, TraceTransform, as_numpy


class RawSliceCapture(SliceCapture):
    def finish(self):
        if self.schedule is None or self.count != len(self.schedule):
            raise RuntimeError('Missing actual ONNX calls')
        # These include the ORIGINAL zero-initialized containers on skipped
        # slices; they are not validated predictions outside the input mask.
        for name, array in self.planes.items():
            self.recorder.save('raw_' + name, array)
        self.recorder.save('raw_median_before_background_rule',
                           np.median(np.stack(list(self.planes.values())), axis=0))
        super().finish()


def export_case(case_dir, model_path, out, threads=2):
    import slicer
    import vtk
    import SimpleITK as sitk
    import onnxruntime as ort
    from ModalityConverterLib.ModelsImpl.FedSynthBrainLiModel import FedSynthBrainLiModel
    from ModalityConverterLib.ModelsImpl.FedSynthBrainBaseModel import FedSynthBrainBaseModel
    from ModalityConverterLib.ModelBase import BaseModel
    from ModalityConverterLib.Utils import customTransformsUtils

    case_dir, model_path, out = Path(case_dir), Path(model_path), Path(out)
    if threads < 1:
        raise ValueError('threads must be >=1')
    model_hash = require_model(model_path)
    expected = json.loads((Path(__file__).parent / 'vendor/upstream_manifest.json').read_text())
    modules = {'FedSynthBrainBaseModel.py': inspect.getsourcefile(FedSynthBrainBaseModel),
               'FedSynthBrainLiModel.py': inspect.getsourcefile(FedSynthBrainLiModel),
               'ModelBase.py': inspect.getsourcefile(BaseModel),
               'customTransformsUtils.py': inspect.getsourcefile(customTransformsUtils)}
    hashes = {name: sha256(path) for name, path in modules.items()}
    if hashes != expected['files_sha256']:
        raise RuntimeError('Installed upstream sources differ from the reviewed snapshot')
    inputs = input_files(case_dir)
    inputs['evaluation_mask'] = inputs.pop('mask')
    native_headers = {}
    for label, name in [('mr', 'mr'), ('ct_reference_only', 'ct'), ('evaluation_mask', 'mask')]:
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(case_dir / (name + '.nii.gz')))
        reader.ReadImageInformation()
        native_headers[label] = {'size_xyz': list(reader.GetSize()),
                                 'spacing_xyz': list(reader.GetSpacing()),
                                 'origin_lps_xyz': list(reader.GetOrigin()),
                                 'direction_lps': list(reader.GetDirection())}
    rec = Recorder(out, {'case_id': case_dir.name,
                        'implementation': 'upstream_slicer_automask_instrumented_exploratory',
                        'inputs': inputs, 'model_sha256': model_hash,
                        'native_source_headers_lps': native_headers,
                        'input_mask_argument': None,
                        'inference_mask_source': 'actual_original_BRAINSROIAuto_on_MRI',
                        'evaluation_mask_usage': 'retained unchanged; never supplied to automatic inference',
                        'upstream_commit': UPSTREAM_COMMIT, 'upstream_files_sha256': hashes,
                        'slicer_version': str(slicer.app.applicationVersion),
                        'slicer_revision': str(slicer.app.repositoryRevision),
                        'upstream_show_all_files': True,
                        'brainsroiauto_threads_original_explicit_parameter': 4,
                        'n4_threads_requested_via_environment': threads,
                        'ort_intra_op_threads': threads, 'ort_inter_op_threads': 1,
                        'model_space_geometry': 'array-only; CopyOrientation is not a native-space mapping',
                        'raw_plane_scope': 'actual unmasked containers; skipped slices retain original zeros',
                        'claim_scope': 'AMENDMENT_04_exploratory_mask_path_comparison_no_clinical_claim',
                        'actual_cli_calls': []})
    mr_node = eval_node = output_node = None
    original_cli_run = slicer.cli.run
    old_thread_env = os.environ.get('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS')
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(threads)

    def geometry(node):
        matrix = vtk.vtkMatrix4x4()
        node.GetIJKToRASMatrix(matrix)
        return np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])

    def traced_cli_run(module, node=None, parameters=None, *args, **kwargs):
        params = dict(parameters or {})
        if module == slicer.modules.brainsroiauto:
            label = 'BRAINSROIAuto'
            if params.get('numberOfThreads') != 4 or params.get('fillValue') != 0:
                raise RuntimeError('Original BRAINSROIAuto parameters changed')
            if params.get('inputVolume') != mr_node.GetID():
                raise RuntimeError('BRAINSROIAuto is not using the actual MRI input')
        elif module == slicer.modules.n4itkbiasfieldcorrection:
            label = 'N4ITKBiasFieldCorrection'
            previous = rec.metadata['actual_cli_calls']
            if len(previous) != 1 or previous[0]['module'] != 'BRAINSROIAuto':
                raise RuntimeError('N4 was not preceded by the original automatic-mask call')
            if params.get('inputImageName') != mr_node.GetID():
                raise RuntimeError('N4 is not using the actual MRI input')
            if params.get('maskImageName') != previous[0]['parameters']['outputROIMaskVolume']:
                raise RuntimeError('N4 is not using the actual generated automatic mask')
        else:
            raise RuntimeError('Unexpected CLI call in the reviewed original pipeline')
        if kwargs.get('wait_for_completion') is not True:
            raise RuntimeError('Expected synchronous original CLI call')
        result = original_cli_run(module, node, parameters, *args, **kwargs)
        entry = {'module': label, 'parameters': params, 'status': result.GetStatusString(),
                 'output_text': result.GetOutputText(), 'error_text': result.GetErrorText()}
        rec.metadata['actual_cli_calls'].append(entry)
        rec.flush('incomplete')
        if result.GetStatus() & result.ErrorsMask or result.GetStatusString() != 'Completed':
            raise RuntimeError(f'{label} did not complete: {entry}')
        if label == 'BRAINSROIAuto':
            mask_node = slicer.mrmlScene.GetNodeByID(params['outputROIMaskVolume'])
            mask_arr = slicer.util.arrayFromVolume(mask_node)
            mask_geo = geometry(mask_node)
            require_binary_mask(mask_arr)
            if mask_arr.shape != mr_arr.shape or not np.allclose(mask_geo, mr_geo, rtol=0, atol=1e-5):
                raise RuntimeError('Actual generated mask is not on the native MRI grid')
            rec.save('mask_generated_native', mask_arr, 'native_array_zyx')
            rec.metadata['generated_mask_native_ijk_to_ras'] = mask_geo.tolist()
            rec.metadata['generated_mask_native_nonzero_voxels'] = int(np.count_nonzero(mask_arr))
        else:
            corrected = slicer.mrmlScene.GetNodeByID(params['outputImageName'])
            corrected_shape = slicer.util.arrayFromVolume(corrected).shape
            corrected_geometry = geometry(corrected)
            if corrected_shape != mr_arr.shape or not np.allclose(corrected_geometry, mr_geo, rtol=0, atol=1e-5):
                raise RuntimeError('Actual native N4 geometry differs from MRI')
            rec.metadata['actual_n4_native_geometry'] = {
                'shape_zyx': list(corrected_shape), 'ijk_to_ras': corrected_geometry.tolist()}
        return result

    try:
        mr_node = slicer.util.loadVolume(str(case_dir / 'mr.nii.gz'))
        eval_node = slicer.util.loadVolume(str(case_dir / 'mask.nii.gz'))
        if not mr_node or not eval_node:
            raise RuntimeError('Could not load real MRI and retained evaluation mask')
        mr_arr = slicer.util.arrayFromVolume(mr_node)
        eval_arr = slicer.util.arrayFromVolume(eval_node)
        mr_geo, eval_geo = geometry(mr_node), geometry(eval_node)
        require_binary_mask(eval_arr)
        if mr_arr.shape != eval_arr.shape or not np.allclose(mr_geo, eval_geo, rtol=0, atol=1e-5):
            raise RuntimeError('Original evaluation mask and MRI grids differ')
        rec.metadata['native_ijk_to_ras'] = mr_geo.tolist()
        rec.metadata['evaluation_mask_native_ijk_to_ras'] = eval_geo.tolist()
        rec.save('mri_native', mr_arr, 'native_array_zyx')
        rec.save('evaluation_mask_native', eval_arr, 'native_array_zyx')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=['CPUExecutionProvider'])
        capture = RawSliceCapture(session, rec)
        model = FedSynthBrainLiModel('fedsynthct_lietal_t1w_brain', 'cpu')
        model.model = capture
        original_transform = model.getPreprocessingTransform
        def traced_transform(_self, maxSize, backgroundValue, isMri=False):
            return TraceTransform(original_transform(maxSize, backgroundValue, isMri),
                                  'mri' if isMri else 'mask', rec)
        model.getPreprocessingTransform = types.MethodType(traced_transform, model)
        output_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLScalarVolumeNode', 'Exploratory_Automask_sCT')
        slicer.cli.run = traced_cli_run
        # Exact original branch. The separate evaluation-mask node is NOT used.
        result = model.runInference(inputVolume=mr_node, outputVolume=output_node,
                                    inputMask=None, showAllFiles=True)
        slicer.cli.run = original_cli_run
        rec.metadata['actual_output_node_geometry'] = {
            'shape_zyx': list(slicer.util.arrayFromVolume(output_node).shape),
            'ijk_to_ras_as_assigned_by_original_CopyOrientation': geometry(output_node).tolist(),
            'interpretation': 'Original display geometry recorded only; NOT accepted as a native-patient mapping after crop/resize/pad'}
        if [c['module'] for c in rec.metadata['actual_cli_calls']] != ['BRAINSROIAuto', 'N4ITKBiasFieldCorrection']:
            raise RuntimeError('Unexpected actual CLI sequence')
        capture.finish()
        actual = rec.save('median_fusion', as_numpy(result))
        reconstructed = np.median(np.stack(list(capture.planes.values())), axis=0)
        reconstructed[capture.mask == 0] = -1024.0
        if not np.array_equal(actual, reconstructed):
            raise RuntimeError('Captured real planes do not reproduce the original median exactly')
        rec.metadata['captured_planes_reproduce_actual_upstream_median_exactly'] = True
        ranges = np.ptp(np.stack(list(capture.planes.values())), axis=0)
        ranges[capture.mask == 0] = 0
        rec.save('crossplane_range', ranges)
        # Distinct status intentionally prevents accidental use in provided-mask parity comparisons.
        rec.flush('complete_exploratory_automask_trace_no_clinical_claim')
    finally:
        slicer.cli.run = original_cli_run
        if old_thread_env is None:
            os.environ.pop('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', None)
        else:
            os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = old_thread_env
        for node in (output_node, eval_node, mr_node):
            if node is not None and node.GetScene() is slicer.mrmlScene:
                slicer.mrmlScene.RemoveNode(node)
    return str(out / 'manifest.json')
