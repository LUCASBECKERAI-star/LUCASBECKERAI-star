# Vorbereiteter vollständiger technischer Lauf: unveränderte 162 Fälle

## Status

Am 8. Dezember 2026 wurden alle fünf direkten Slicer-Vergleiche und die unabhängige A001-Wiederholung abgeschlossen. Die begründete technische Ausführungsentscheidung liegt in `review/Slicer_Technical_Replay_Decision_20261208.md`; das Gate bindet ihren konkreten Hash sowie den geprüften Quellenstand. Die Freigabe betrifft die vollständige historische Neuberechnung mit der gelieferten Maske. Sie ist keine formale Slicer-Äquivalenz-, CT-Genauigkeits- oder Einreichungsfreigabe. Der tatsächliche Laufstatus wird separat im Ausführungsbeleg geführt.

Der Workflow reagiert ausschließlich auf einen gezielten Push der Workflow- oder Gate-Datei auf dem isolierten Forschungsbranch oder einen manuellen Aufruf. Jeder Worker prüft die Freigabe und Quellen erneut. Nach erfolgreicher vollständiger Aggregation laufen die festen regionalen QA-Regressionen und der separate wiederverwendbare Stress18-Workflow. Stress18 erhält die tatsächliche Run-ID des Primärlaufs und bindet die erst dann vorhandenen Aggregate; sein eigener Workflow hat keinen unabhängigen Push-Trigger.

## Exakte Kohorte

`protocol/primary_162_frozen.csv` ist unverändert. SHA256: `f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437`. Es bleiben 162 Fälle, je 54 aus den anonymisierten Zentren A/B/C. `cohort_lock.json` bindet diese Liste in ihrer bestehenden Reihenfolge an 27 Gruppen zu sechs Fällen. Die 18 im historischen Primärmanifest fehlenden Fälle werden nicht ergänzt; technische Stress- oder Resize-Kontrollen vergrößern die Primärkohorte nicht.

## Rechenpfad und Abgrenzung

`run_compact_case.py` ruft dieselben archivierten N4-, Transformations-, Normalisierungs- und ONNX-Funktionen auf wie der aktuelle instrumentierte Headless-Pilot. Es handelt sich um eine neue, kompakte Instrumentierung dieses Pfades, nicht um eine unveränderte Kopie des alten `full_worker.py`. Der alte Worker löschte seine großen Bildoutputs; die neue Fassung erhält sie vollständig.

MRT, CT, float32-Maske und die drei Netzwerkausgaben bleiben als `case_modelspace.npz` erhalten. Alle sechs Arrays sind float32 und werden mit verlustfreier ZIP-Kompression ohne Quantisierung gespeichert. Jedes Array wird nach dem Schreiben wieder eingelesen und auf exakte Gleichheit geprüft. Die originalen nativen MRI-, CT- und Maskendateien bleiben unverändert in separaten Fallartefakten. Nur die drei detaillierten Pilotfälle und die zwei technischen Resize-Kontrollen erhalten die zusätzlichen vollständigen Zwischenstufen.

Die Netzwerkschnittstelle behält die archivierten Maskenregeln bei: Slice-Ausführung bei mindestens einem exakten Maskenwert 1, Hintergrundsetzung bei exakt 0 und Erhaltung fraktionaler Ränder. CT wird bei abweichendem Raster nach dem ursprünglichen linearen Resampling auf das MRT-Raster gebracht. Eine abweichende native Maskengeometrie führt hingegen zu einem ausdrücklich unvollständigen Fall: Dieser Pfad führt keine ungeplante Maskenregistrierung durch. Nichtendliche Arrays werden vor der Normalisierung abgewiesen.

Die Dateien im Modellraster besitzen keine neu erfundene Patientenraum-Affine. Native Header und Originaldateien bleiben erhalten; die separate Geometrieprüfung dokumentiert Form, Raster und möglichen Crop-Verlust. Header-Übereinstimmung beweist keine anatomische Registrierungsgenauigkeit.

## Berechnung und Ressourcen

Jede Gruppe läuft sequentiell in sechs separaten Fallprozessen. Dadurch werden N4-/ONNX-Arbeitsspeicher zwischen Fällen freigegeben. Höchstens zwei Gruppen laufen gleichzeitig; jeder Fall fordert zwei CPU-Threads für N4 und ONNX an. Der Workflow verwendet Python 3.11 und fest gepinnte Hauptpakete. Die tatsächliche Patch-Version und Paketliste werden je Job gespeichert. Die lokalen Wiederholungen unter Python 3.12.16 sind davon getrennt dokumentiert.

Die bisherigen drei echten Fälle benötigten jeweils ungefähr vier bis fünf Minuten für N4 und Inferenz, zuzüglich Laden und Speichern. Sechs Fälle sind daher grob mit 30 Minuten plus Download und Auswertung zu planen; das ist keine garantierte Laufzeit. 27 Gruppen bei maximal zwei parallelen Jobs entsprechen ungefähr sieben bis neun Stunden bei vergleichbarer Leistung. Pro Job ist ein Timeout von 100 Minuten vorgesehen, damit begrenzte Wiederholungen vorübergehender Downloadfehler Platz haben.

Die drei bisher gespeicherten NPZs sind etwa 73–80 MB groß; 162 ähnlich große Dateien entsprechen grob 12–13 GB zuzüglich Originaldaten. Die Artefakte werden pro Fall getrennt, sodass für Übernahme und Sicherung nicht die gesamte Kohorte gleichzeitig auf den lokalen Datenträger passen muss. Die Größe einzelner weiterer Fälle ist noch nicht gemessen.

## Herkunft und Fehlerbehandlung

Der explizite Extractor lädt ausschließlich die übergebenen Fall-IDs aus der öffentlichen SynthRAD-Task1-Datei. Ein Wechsel zu Array-Indizes oder einer impliziten Auswahl aus 60 Fällen pro Zentrum ist ausgeschlossen. Jede ID muss in der unveränderten 162er Liste stehen. Vor Speicherung jedes Members ist die ZIP-CRC-Prüfung aktiv; danach werden die unveränderten Bytes gehasht, Gzip-CRC und NIfTI-Payload geprüft. Die vollständige 14-GB-Archivprüfsumme wird nicht erneut berechnet und darf daher nicht als geprüft angegeben werden.

Nur vorübergehende öffentliche GET-Fehler werden maximal viermal nach dem ersten Versuch wiederholt. Authentifizierungsfehler, permanente HTTP-Fehler und CRC-Fehler werden nicht wiederholt. Teilweise Downloads und Teiloutputs erhalten einen unvollständigen Status und werden zur Fehlerklärung aufbewahrt. Sie werden nicht still aus der Kohorte entfernt oder als erfolgreiche Auswertung gezählt.

## Auswertungen und Identitätssicherung

Vor Laden eines NPZ werden Fall-ID, Zentrum, Abschlussstatus, Modellhash, ursprünglicher NPZ-Pfad, Größe und SHA256 gegen das Producer-Manifest geprüft. Der Compact-Worker bindet zudem alle drei nativen Dateien an die CRC-geprüften Erwerbsbelege des richtigen Archivmembers. Wiederverwendung desselben MRTs, CTs oder NPZs unter anderen Fall-IDs wird zurückgewiesen.

Regionale QA-Features werden aus den sCT-Planes und der unveränderten gelieferten Maske abgeleitet. Referenz-CT dient ausschließlich als Auswertungsziel beziehungsweise zur nachträglichen Stratifizierung. Die Bildberechnung verändert das Synthesemodell nicht. Nach erfolgreicher vollständiger Aggregation führt ein eigener nachgeschalteter Job die bereits festgelegten regionalen QA-Regressionen aus. Er benutzt eine separat gepinnte sklearn-/NumPy-/SciPy-/pandas-Umgebung, prüft den Run, den Commit, alle Aggregatprüfsummen und den exakten Primärmanifesthash vor jedem Fit. Alle vier Merkmalsgruppen, beide Ziele und alle festgelegten gepaarten Vergleiche werden unabhängig vom Ergebnis berichtet. Bei unvollständiger Kohorte wird kein QA-Fit gestartet. Es gibt keine Hyperparametersuche, kein Nachtraining des Synthesemodells und keinen neuen externen Validierungsanspruch.

Die Fehlerzerlegung nutzt disjunkte CT-Intensitätsgruppen innerhalb der unveränderten Maske. Grenzflächen und Randkonnektivität werden als operationale Rastermerkmale bezeichnet, nicht als validierte anatomische Segmentierungen. Neue Knochen-Dice-Werte wenden identische Masken-ROIs auf CT und sCT an. Der historische Ganzwürfel-Dice bleibt separat als `historical_whole_cube_dice` erhalten; beide Kennzahlen werden nicht vermischt.

Für den direkten Vergleich mit der früheren Haupttabelle werden außerdem die historischen MAE-/RMSE-/Bias-, SSIM-, PSNR- und globalen QA-Korrelationen mit ihren damaligen Funktionsdefinitionen erhalten. Die zwei Ausgaben `historical_reproduction_metrics.csv` und `historical_reproduction_qa.csv` bewahren insbesondere die frühere Überlappung bei exakt 200 HU und den alten festen Sampling-Seed. Sie dienen nur der Reproduktion der alten Analyse; die neue disjunkte Zerlegung und die korrigierten identischen ROI-Dice sind davon getrennt. CT-Werte unter −200 HU bleiben Teil der Gesamtauswertung und erhalten in der neuen Analyse eine eigene neutrale Intensitätsgruppe. Sie werden nicht als anatomisch nachgewiesene Luft bezeichnet. Auch die alte Spaltenbezeichnung `bone_air_boundary` beschreibt lediglich die damalige Zwei-Voxel-Morphologie um CT≥200 HU, keine validierte Knochen-Luft-Grenze.

`aggregate_frozen.py` akzeptiert ausschließlich alle 27 vollständigen Gruppen und exakt die 162 eingefrorenen IDs. Es prüft alle kleinen Summary-Payloads, die Source-/Output-Identitäten sowie erwartete Tabellenzeilen. Die große Bilddatenmenge wird nicht nochmals für diese Aggregation heruntergeladen; diese Einschränkung wird ausdrücklich im Bericht festgehalten. Ein fehlgeschlagener Rechen- oder Sicherungsjob verhindert die Freigabe eines vollständigen Aggregats.

## Dateien und Aufruf nach technischer Freigabe

Repositorypfade:

- Code in `fedsynth_audit/full162/`.
- Gemeinsame archivierte Funktionen in `fedsynth_audit/parity_stress/`.
- Auswertungen in `fedsynth_audit/regionalqa/`, `fedsynth_audit/inspect_error_origin.py` und `fedsynth_audit/native_geometry_audit.py`.
- Workflow `.github/workflows/fedsynth-full162-preserved.yml` aus der vorbereiteten lokalen Workflowdatei.

Vor der Freigabe wird ein konkreter Slicer-Prüfentscheid mit Hash in `full162_release_gate.json` referenziert. `source_code_sha256.json` wird nach etwaigen notwendigen Korrekturen bewusst neu eingefroren und sein Hash ebenfalls in das Gate eingetragen. Danach kann der koordinierende Arbeitslauf den Workflow durch gezielten Push der Startdateien auf dem isolierten Forschungsbranch starten. Dafür ist kein Workflow-Dispatch-Werkzeug oder Defaultbranch-Merge erforderlich. Der zusätzliche manuelle Trigger bleibt verfügbar, falls später eine passende Schnittstelle vorliegt. Kein Merge, Deployment oder Manuskriptversand ist Bestandteil dieses Workflows.

Die nachgelagerte QA-Stufe benötigt nur die kleinen zusammengeführten Tabellen. Ihre Fits, Rohvorhersagen, Fehlerfälle, bedingten Bootstrapintervalle, tatsächlichen Paketversionen und Eingabeprüfbelege werden separat im Artefakt `fedsynth162-fixed-regional-qa` erhalten. Die drei beobachteten Zentren bleiben explorative Entwicklungsdaten; die Intervalle berücksichtigen keine Variabilität über neue Zentren oder die wiederholte Modellauswahl.

Der entsprechende direkte Einzelgruppenaufruf lautet beispielsweise:

```bash
python fedsynth_audit/full162/run_chunk.py \
  --data originals \
  --model model/fedsynthct_lietal_t1w_brain.onnx \
  --cohort fedsynth_audit/protocol/primary_162_frozen.csv \
  --batch A00 --threads 2 --out result
```

Die `originals` müssen dabei zuvor exakt für die sechs eingefrorenen IDs dieser Gruppe mit vollständigem Erwerbsbeleg beschafft worden sein. Das Beispiel ist keine Aufforderung, das technische Freigabe-Gate zu überspringen.

Die bestehenden Daten bleiben eine technische Auswertung einer öffentlichen Entwicklungs-/Trainingsveröffentlichung mit ungeklärter Überlappung zur Checkpoint-Entwicklung. Weder Fallzahl noch Reproduzierbarkeit machen daraus automatisch eine externe klinische Validierung oder einen Nachweis diagnostischer CT-Gleichwertigkeit.
