# Ergänzende Fehler- und Geometrieaudits

Diese zwei kleinen, deskriptiven Audits ändern weder Bilddaten noch Auswertungsmasken. Die ursprüngliche Maskenunterstützung bleibt `mask != 0`. Kein Teil dieser Auswertung belegt diagnostische Gleichwertigkeit mit CT.

## 1. Fehlerursprung auf dem gemeinsamen Modellraster

```bash
python inspect_error_origin.py --manifest cases.csv --out error_origin_results
```

Die Eingabe ist derselbe `case_id,center,npz_path`-Manifest wie bei der regionalen QA. Jedes echte NPZ muss `mr`, `ct`, `mask`, `plane0`, `plane1` und `plane2` enthalten. Die mediane Fusion wird unverändert aus den drei Ebenenvorhersagen berechnet.

CT-Werte `< -200 HU` werden auf dem **gesamten 3D-Modellwürfel** mit sechs Nachbarn je Voxel in zusammenhängende Komponenten zerlegt. Dazu gehören auch Bereiche außerhalb der ursprünglichen Maske und gegebenenfalls künstliches Padding. Eine Komponente gilt als randverbunden, wenn sie mindestens eine der sechs Würfelflächen berührt. Anschließend erfolgt die Auswertung ausschließlich innerhalb der unveränderten ursprünglichen Maskenunterstützung.

Die fünf disjunkten Gruppen sind:

- CT `< -200 HU`, randverbunden;
- CT `< -200 HU`, nicht randverbunden;
- CT `>= -200 und < 200 HU`;
- CT `>= 200 und < 500 HU`;
- CT `>= 500 HU`.

**Randverbunden und nicht randverbunden sind operationale Topologie-/Intensitätsgruppen. Sie sind kein anatomischer Nachweis für Außen- oder Innenluft.** Ausschnitt, Padding, Interpolation, Partialvolumen und schmale Niedrig-CT-Verbindungen können diese Zuordnung beeinflussen. Nichtfinite CT-Werte außerhalb der Maske verhindern die Topologieauswertung ebenfalls, weil sie die Verbindungen beeinflussen könnten.

Ausgegeben werden pro Fall und Gruppe Voxelzahl, Anteil der ursprünglichen Unterstützung, mittlerer CT-/sCT-Wert, MAE, vorzeichenbehafteter Bias sowie der absolute Fehlerbeitrag zur globalen MAE. Die fünf Beiträge müssen zusammen genau die MAE der unveränderten vollständigen Unterstützung ergeben. Zusätzlich werden Voxelzahl, gewichteter Bias und gewichtete CT-/sCT-Mittelwerte geprüft. Leere Gruppen bleiben sichtbar; nicht definierte Mittelwerte oder Anteile bei insgesamt null Fehler werden nicht erfunden.

Dateien: `error_origin_by_case.csv`, `case_status.csv`, `decomposition_checks.json` und `provenance.json`. Fehlgeschlagene Fälle bleiben im Statusbericht erhalten und führen zu einem unvollständigen Gesamtstatus. Es werden keine gepoolten positiven Schlussfolgerungen aus den verbleibenden erfolgreichen Fällen erzeugt.

## 2. Geometrie der bereitgestellten Originalvolumina

```bash
python native_geometry_audit.py --manifest native_cases.csv --out native_geometry_results
```

`native_cases.csv` benötigt `case_id,center,mr_path,ct_path,mask_path`. Relative Pfade beziehen sich auf das Manifestverzeichnis. Optional kann `transform_json` auf ein tatsächlich exportiertes Trace-Manifest mit `array_transform` zeigen. Ohne diesen Eintrag berechnet der Audit den dokumentierten zentralen Crop auf maximal `(328,256,328)` in Array-Reihenfolge **z,y,x** und kennzeichnet ihn als aus der Regel berechnet, nicht als beobachtete Trace-Stufe.

Der Audit liest Größe, Voxelabstand, Ursprung und Richtungen über SimpleITK sowie aktive qform-/sform-Matrizen über NiBabel. SimpleITK-LPS wird für den Readervergleich nach NIfTI-RAS umgerechnet. Bekannte räumliche Einheiten werden in Millimeter umgerechnet; unbekannte Einheiten werden nicht stillschweigend als Millimeter behandelt. Aktive widersprüchliche qform-/sform-Matrizen werden markiert. Nicht aktive Matrizen (`code=0`) werden nicht als zweite bestätigte Geometrie behandelt.

Die Gridprüfung verwendet ausschließlich eine absolute Toleranz von `1e-5`, keine versteckte relative Toleranz. **Gleiche Gridmetadaten belegen keine anatomische Registrierung.** Der Begriff „native“ bezeichnet hier das ursprüngliche bereitgestellte NIfTI-Raster, nicht zwingend das ursprüngliche Scanner-/DICOM-Akquisitionsraster.

Nur wenn Maske und MRI dasselbe Raster besitzen, wird bestimmt, wie viele ursprünglich nichtnull Maskenvoxel der deklarierte beziehungsweise aufgezeichnete Crop ausschließen würde. Voxelanteil und gegebenenfalls fractional mask weights werden getrennt berichtet. Es findet keine Resampling-, Registrierungs-, Erosions- oder Maskenersatzoperation statt. Verluste beim späteren Resize oder eine native inverse Transformation werden durch diesen Crop-Audit nicht validiert.

Dateien: `native_image_headers.csv`, `native_grid_comparisons.csv`, `native_crop_mask_loss.csv`, `native_geometry_details.json`, `case_status.csv` und `provenance.json`.

## Abhängigkeiten und Softwaretests

NumPy, pandas, SciPy; für den Geometrieaudit zusätzlich SimpleITK und NiBabel. Die isolierte Projektlaufzeit ist `/workspace/scratch/732472b592e8/research_runtime/bin/python`.

```bash
python -m unittest -v test_error_geometry
```

Am 8. Dezember 2026 bestanden **12 Tests**, ohne Fehler und ohne ausgelassene Tests, in 0,039 Sekunden. Eingesetzt wurden kleine künstliche Arrays und temporäre NIfTI-Dateien ausschließlich zur Softwareprüfung. Die Tests prüfen unter anderem sechs statt 26 Nachbarn, Komponentenpfade außerhalb der Maske, exakte HU-Grenzen, fehlgeschlagene Fälle, LPS/RAS, qform/sform-Konflikte, unbekannte Einheiten und unveränderte Quelldateien. Diese Testdaten sind keine Patientenresultate.
