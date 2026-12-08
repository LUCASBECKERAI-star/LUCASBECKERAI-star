# FedSynthCT: technische Parität und entkonfundierte Stressanalyse

Stand: 8. Dezember 2026. **Prüf- und Rechenwerkzeuge, noch kein Nachweis numerischer Slicer-Parität.** Die Softwaretests verwenden ausdrücklich künstliche kleine Arrays; sie sind keine Fälle und liefern keine Paper-Ergebnisse.

## Zweck und Abhängigkeiten

Die bisherige Stressroutine kombinierte bei Blur und Down/Up jeweils den Filter mit einem zusätzlichen Nullsetzen außerhalb der verarbeiteten Maske. Diese Version trennt beide Operationen und erhält die unveränderten float32-Ausgaben. Der zweite Zweck ist der direkte Vergleich des tatsächlich in Slicer ausgeführten N4-/Transform-/Inferenzpfads mit dem archivierten Headless-Pfad.

Der Headless-Code wird aus den unveränderten drei Dateien in `vendor/headless/` importiert. Er stammt aus dem archivierten Projektstand `d01ae75ead4511556d024ae4097e2a6c957267d8`; die Dateihashes stehen in `vendor/source_manifest.json`. Der Slicer-Exporter prüft vier verwendete Pythondateien gegen den Upstreamstand `6dbc764e38ee71756b408cc9257ff6e26bfdc449`. Eine abweichende installierte Erweiterung führt zum Abbruch, nicht zu einem stillen Versionswechsel.

`requirements-inference.txt` ist eine festgelegte Reproduktionsumgebung auf Basis der historisch dokumentierten Kernversionen. Die Versionen von ONNX und Matplotlib waren dort nicht vollständig belegt; die hier gesetzten Versionen sind **neu festgelegte Abhängigkeiten**, keine Behauptung über den historischen Lauf. Das aktuell verfügbare Python ist 3.12.16; es ersetzt keinen bestätigten Wiederholungslauf unter Python 3.11. Jeder reale Lauf dokumentiert seine tatsächlichen Versionen.

Für die Softwaretests reichen Python, NumPy und SciPy. Für reale Headless-Läufe werden zusätzlich die Abhängigkeiten in der Requirements-Datei benötigt. Für den Slicer-Lauf sind eine echte 3D-Slicer-Installation mit dem N4-CLI-Modul, MONAI/Torch/ONNX Runtime und die geprüfte ModalityConverter-Erweiterung erforderlich. **Slicer-Code wurde in dieser Chat-Umgebung mangels Slicer noch nicht ausgeführt.**

## Reale Eingänge

Pro explizit gewähltem Fall:

```
data/<case_id>/mr.nii.gz
data/<case_id>/ct.nii.gz
data/<case_id>/mask.nii.gz
```

MRI und native Maske müssen im identischen Raster liegen; die Maske muss binär 0/1 und nicht leer sein. Das hält die explizite Maskenvariante zwischen Slicer und Headless identisch. CT wird gegebenenfalls für die Auswertung auf MRI resampelt und dieser Schritt protokolliert. Die automatische BRAINSROIAuto-Maske ist eine **separate Sensitivitätsanalyse**; sie wird hier nicht unbemerkt anstelle der gelieferten Maske eingesetzt.

Exakter Checkpoint: `fedsynthct_lietal_t1w_brain.onnx`, SHA-256:

```
52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda
```

Kein Checkpointdownload erfolgt aus diesen Skripten. Insbesondere ruft der Slicer-Exporter `BaseModel.loadModel()` nicht auf. Der am Originalcommit nachgelesene Konstruktor lädt keine Dateien und führt keine Downloads durch. Statt einer ungeprüften Cache-Datei wird genau der geprüfte lokale Checkpoint mit expliziter CPU-Session verwendet.

## 1. Headless-Stufenexport

Beispiel mit den historischen drei Pilotfällen; `1BC001` ist kein zusätzlicher unabhängiger Fall der eingefrorenen 162er-Hauptkohorte:

```bash
python run_headless.py \
  --data /absolute/data/brain \
  --case-ids 1BA001 1BB002 1BC001 \
  --model /absolute/models/fedsynthct_lietal_t1w_brain.onnx \
  --out /absolute/results/headless_run1 \
  --threads 1
```

Der Ausgabepfad muss neu oder leer sein. Gespeichert werden N4-Ergebnis, Crop, Area-Resize, Padding, Normalisierung, verarbeitete Maske, alle drei sCT-Ebenen, tatsächliche Medianfusion und Disagreement. Jeder `.npy`-Datensatz ist float32 und wird gehasht; ein unvollständiger Lauf bleibt im Manifest als unvollständig erkennbar. Ein Fehler löscht keine alten Ergebnisse.

`case_modelspace.npz` enthält die Schlüssel `ct`, `mr`, `mask`, `plane0`, `plane1`, `plane2`, jeweils float32 auf demselben 256³-Raster. `cases.csv` enthält `case_id,center,npz_path`. Die NPZ-Pfade sind absolute Pfade des laufenden Systems und müssen nach einem Transfer angepasst werden; die Dateihashes bleiben unverändert. Dieses Format ist die Schnittstelle zur regionalen QA-Auswertung.

## 2. Unabhängiger Slicer-Stufenexport

Einen eigenen Slicer-Prozess für die Prüfung öffnen. Die Originaleingabedateien dürfen nicht mit vorher in der Szene bearbeiteten Volumes vertauscht werden. In der Slicer-Python-Konsole:

```python
import sys
sys.path.insert(0, "/absolute/package/code/parity_stress")
from slicer_export import export_case
export_case(
    case_dir="/absolute/data/brain/1BA001",
    model_path="/absolute/models/fedsynthct_lietal_t1w_brain.onnx",
    out="/absolute/results/slicer_run1/1BA001",
    threads=1,
)
```

Für jeden Prüffall wiederholen; zusätzlich mindestens einen Fall einschließen, bei dem tatsächlich Area-Resize erforderlich ist. Zwei getrennte Slicer-Exporte derselben Eingänge dienen der Wiederholbarkeit. Die Fälle werden vor dem Headless-versus-Slicer-Ergebnis festgelegt.

Der Exporter ruft die unveränderte `FedSynthBrainBaseModel.runInference`-Methode auf. Darin wird das reale Slicer-N4-CLI ausgeführt. Für die Transformstufen wird der originale Compose einmal unverändert ausgeführt und dessen Ergebnis an die Originalinferenz zurückgegeben. Ein separater, instrumentierter Replay der gleichen Transformobjekte liefert Zwischenstufen; dessen Endergebnis muss bitgenau mit dem originalen Compose übereinstimmen. Tatsächliche ONNX-Aufrufe werden protokolliert, die Ebenen rekonstruiert und ihre Medianfusion muss exakt dem tatsächlichen Upstream-Rückgabewert entsprechen.

Die CPU-ONNX-Threadzahl wird in beiden Varianten explizit gesetzt. Für den N4-Unterprozess wird `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` angefordert; die effektive Threadzahl innerhalb des Slicer-CLI ist damit **nicht unabhängig verifiziert** und wird im Manifest entsprechend gekennzeichnet. Die Wiederholungsmessung bleibt erforderlich. Die Slicer-Version/-Revision und alle Quellhashes werden aufgezeichnet.

Die Erweiterung kann einen zusätzlichen N4-Volumenknoten in dieser eigenen Prüfsitzung zurücklassen. Der Exporter entfernt nur die von ihm selbst ausdrücklich angelegten Eingabe-/Ausgabeknoten; andere Szenenknoten und Originaldateien bleiben erhalten.

## 3. Stufen vergleichen und erst danach Parität beurteilen

```bash
python compare_stages.py \
  --a /absolute/results/headless_run1/1BA001 \
  --b /absolute/results/slicer_run1/1BA001 \
  --out /absolute/results/differences_1BA001.json
```

Ohne bereits festgelegte Toleranzen ist der Status immer `NOT_ADJUDICATED_NO_DECLARED_TOLERANCES` — selbst bei identischen Zahlen. Zunächst getrennte Slicer-Wiederholungen vergleichen, die fachlich begründete Toleranzpolitik unter Versionskontrolle festlegen und erst dann den abschließenden Vergleich mit `--policy` ausführen. Die Vorlage enthält absichtlich keine erfundenen Standardtoleranzen. Ein nachträglich passend gewählter Grenzwert wäre kein überzeugender Paritätsnachweis.

Der Vergleich prüft Eingangshashes, Checkpointidentität, Vollständigkeit, Ausgabedateihashes, Form, Dtype, tatsächliche Voxelunterschiede sowie die exakte Null-Hintergrundmaske und die mit `mask == 1` aktivierten Slices. Gleiche Mittelwerte genügen nicht. Ausgegeben werden mittlere, 95./99.-Perzentil- und maximale absolute Unterschiede; für Modellstufen zusätzlich innerhalb/außerhalb der Referenzmaske.

Selbst der Status `WITHIN_DECLARED_STAGE_TOLERANCES_FOR_THIS_CASE_ONLY` gilt nur für den überprüften Fall, die geprüfte Umgebung und diese Eingänge. Er beweist weder HU-Genauigkeit noch valide Patientengeometrie oder diagnostische Gleichwertigkeit. Die 256³-Arrays erhalten ausdrücklich **keine erfundene Patientenaffine**. Native Geometrie und die Arraytransformation werden dokumentiert; ein valider inverser physikalischer Export ist ein eigener Arbeitsschritt.

## 4. Entkonfundierte Stressanalyse

Mit realen NPZ-Daten aus Schritt 1:

```bash
python run_stress.py \
  --cases-csv /absolute/results/headless_run1/cases.csv \
  --model /absolute/models/fedsynthct_lietal_t1w_brain.onnx \
  --out /absolute/results/stress_corrected_run1 \
  --threads 1
```

Es gibt zehn fest definierte Arme:

| Arm | Operation |
|---|---|
| baseline | Unveränderter normalisierter MRI-Cube |
| background_zero | Nur Werte bei `mask == 0` auf null setzen |
| noise_0.03 / noise_0.06 | Historische deterministische Noise-Folge innerhalb `mask != 0` |
| blur_filter_only | Historischer Gaussian-Filter auf dem gesamten Cube, kein nachträgliches Nullsetzen |
| blur_filter_then_zero | Derselbe Filter plus Nullsetzen; entspricht dem historischen Blur-Arm |
| blur_filter_restore_background | Derselbe Filter, danach ursprünglichen Außenhintergrund zurücksetzen |
| downup_filter_only | Historisches lineares Half/Double auf dem gesamten Cube |
| downup_filter_then_zero | Half/Double plus Nullsetzen; entspricht historischem Down/Up |
| downup_filter_restore_background | Half/Double, danach ursprünglichen Außenhintergrund zurücksetzen |

Masken bleiben in allen Armen unverändert. Die MRI wird nach dem Störschritt nicht erneut normalisiert. Noise benutzt den gleichen case-ID-basierten Seed und denselben aufeinanderfolgenden RNG-Strom wie der alte Code; die beiden Noise-Stärken sind dadurch keine unabhängig gezogenen Replikate. Diese Stressoren sind technische Eingangsmanipulationen, keine validierte Simulation von Scannern oder Erkrankungen.

Pro Arm bleiben MRI, alle drei unveränderten float32-sCT-Ausgaben, Medianfusion, Range und MAD als verlustfrei komprimierte NPZ erhalten. Referenz-CT und Maske werden nicht pro Arm dupliziert; das gehashte Quell-NPZ wird im Manifest referenziert und muss zusammen mit dem Stresspaket gesichert werden. Eingangsänderungen werden innerhalb und außerhalb der Maske getrennt quantifiziert.

Die Hauptausgabe ist eine Fall-Arm-Tabelle. CT-Gruppen sind disjunkt: `<−200`, `−200 bis <200`, `200 bis <500`, `≥500`; `bone_ge200` ist zusätzlich der kombinierte Knochenendpunkt. Die neue Grenzziehung unterscheidet sich bewusst von der früheren überlappenden Soft-/Bone-Definition bei exakt 200 HU. Für MAE/Bias wird float64 akkumuliert. Kleine Abweichungen zur alten Tabelle durch Rechenpräzision oder die dokumentierte Gruppendefinition sind nicht automatisch ein Modellunterschied.

`paired_contrasts.csv` enthält je Fall den isolierten Background-Effekt, Filtereffekte mit festem Außenhintergrund, den zusätzlichen Effekt des Nullsetzens nach Filterung und die deskriptive Filter×Nullsetzen-Interaktion. Auswertungen und Konfidenzintervalle müssen anschließend auf Fallebene erfolgen; weder Slices noch Voxel sind unabhängige Patienten. Die Datei enthält absichtlich keine irreführenden voxelbasierten Signifikanzangaben.

`--prepare-inputs-only` erzeugt ausschließlich kontrollierte Eingangsarme ohne Inferenz. Der Status lautet dann ausdrücklich `complete_input_perturbations_no_inference`. Diese Ausgaben dürfen nicht als sCT-Ergebnis ausgegeben werden.

## 5. Softwareprüfung

```bash
python -m unittest -v test_software.py
```

Die 17 bisherigen Softwaretests prüfen unter anderem exakt reproduzierte alte Blur-/Downup-Operationen, getrennte Innen-/Außenmanipulationen, deterministische Noise, unveränderte Eingabearrays, disjunkte CT-Schwellen, die Interaktionsarithmetik, Erkennung manipulierter Hashes und das Ausbleiben einer Paritätsbehauptung ohne Toleranzpolitik. Alle bestanden am 8. Dezember 2026 mit kleinen künstlichen Arrays.

**Nicht getestet:** tatsächliche Slicer-Ausführung, tatsächliche neue ONNX-Inferenz und vollständiger End-to-End-Lauf auf realen Eingängen. Diese Punkte benötigen die genannten Eingänge und Umgebungen. Die Dateien sind vorbereitet und softwaregeprüft, nicht klinisch validiert.

## Abgrenzung zu weiteren Arbeitspaketen

Dieses Paket trainiert weder einen Refiner noch neue Fusionsgewichte. Es bildet zuerst die technische Vergleichsbasis und die unveränderten Volumenausgaben, die für regionale QA und faire nachfolgende Modelle nötig sind. Die bekannte 162er-Kohorte bleibt retrospektiv/post hoc. Eine spätere unabhängige Qian-Kohorte, eine Readerstudie und die Prüfung von Trainingsüberlappung sind hiermit nicht erledigt.
