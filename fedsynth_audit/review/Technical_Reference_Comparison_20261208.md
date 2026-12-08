# Technischer Referenzvergleich: echte 3D-Slicer-Ausführung und historischer Headless-Pfad

**Geltungsbereich: ausschließlich der unveränderte Originalzweig mit explizit übergebener SynthRAD-Maske.** Die Ergebnisse belegen keine diagnostische Gleichwertigkeit mit CT, keine klinische Verwendbarkeit und keine korrekte Rückabbildung ins native Patientenraster. Die automatische MRI-Maskenerzeugung (`inputMask=None`) war nicht Bestandteil dieser Vergleiche.

## Ergebnis

Fünf echte Fälle wurden vollständig in Slicer und im Headless-Pfad berechnet. Zusätzlich wurde A001 in einer unabhängigen echten Slicer-Ausführung wiederholt. Alle 15 aufgezeichneten Stufen des A1/A2-Paars sind exakt gleich, einschließlich N4 und aller drei Einzelrichtungen. Die gesamten Trace-Manifeste dieses Wiederholungspaars haben denselben SHA256.

Die angegebenen HU-Differenzen vergleichen zwei Implementierungen desselben Modells; sie sind keine Fehlermaße gegenüber dem Referenz-CT. Alle Mittelwerte und Perzentile unten beziehen sich auf dieselbe ursprüngliche nichtnullige SynthRAD-Maske. Außerhalb dieser gemeinsamen Maske setzen beide Pfade das Ergebnis auf denselben Hintergrundwert.

| Fall | Ausgabe | Mittlere absolute Differenz (HU) | P99 (HU) | Maximum (HU) |
|---|---|---:|---:|---:|
| 1BA001 | median_fusion | 0.00364553 | 0.03033447 | 0.17007446 |
| 1BA001 | plane0 | 0.00374157 | 0.02999069 | 0.21578979 |
| 1BA001 | plane1 | 0.00379072 | 0.03210266 | 0.23669434 |
| 1BA001 | plane2 | 0.00363617 | 0.03082275 | 0.15377808 |
| 1BB002 | median_fusion | 0.00067642 | 0.00607300 | 0.04614258 |
| 1BB002 | plane0 | 0.00070064 | 0.00623322 | 0.02693176 |
| 1BB002 | plane1 | 0.00069499 | 0.00630188 | 0.05203247 |
| 1BB002 | plane2 | 0.00070957 | 0.00634766 | 0.03216553 |
| 1BC001 | median_fusion | 0.00137126 | 0.01177979 | 0.07113647 |
| 1BC001 | plane0 | 0.00134665 | 0.01232910 | 0.07931519 |
| 1BC001 | plane1 | 0.00148236 | 0.01193237 | 0.06857300 |
| 1BC001 | plane2 | 0.00151281 | 0.01342773 | 0.09130096 |
| 1BB152 | median_fusion | 0.00094484 | 0.00837708 | 0.07067871 |
| 1BB152 | plane0 | 0.00100939 | 0.00942993 | 0.08364868 |
| 1BB152 | plane1 | 0.00095340 | 0.00860596 | 0.06512451 |
| 1BB152 | plane2 | 0.00102128 | 0.00903320 | 0.07153320 |
| 1BC022 | median_fusion | 0.00319588 | 0.02664185 | 0.22427368 |
| 1BC022 | plane0 | 0.00319871 | 0.02648926 | 0.22573853 |
| 1BC022 | plane1 | 0.00335430 | 0.02798462 | 0.21965599 |
| 1BC022 | plane2 | 0.00313596 | 0.02532614 | 0.18692017 |

## Masken, Aktivierung und Transformabdeckung

| Fall | Native/Crop/Resize/Pad-Masken | Aktive Slices Slicer = Headless (Achsen 0/1/2) | Erste abweichende Stufe |
|---|---|---|---|
| 1BA001 | Alle exakt gleich | 204 / 226 / 212 | mri_n4 |
| 1BB002 | Alle exakt gleich | 172 / 220 / 183 | mri_n4 |
| 1BC001 | Alle exakt gleich | 186 / 219 / 204 | mri_n4 |
| 1BB152 | Alle exakt gleich | 256 / 206 / 197 | mri_n4 |
| 1BC022 | Alle exakt gleich | 219 / 256 / 247 | mri_n4 |

In allen Fällen stimmen die exakte Null-Unterstützung und die exakte Eins-basierte Aktivierung der Inferenzslices überein. A001/B002/C001 allein decken kein tatsächliches Area-Downsampling ab. Die vor Ergebniseinsicht anhand der Transformklasse ergänzten Fälle B152 und C022 prüfen die z- beziehungsweise x-Verkleinerung einschließlich fraktionaler Modellmasken. C001 bleibt ein zusätzlicher technischer Fall außerhalb der eingefrorenen primären 162 Fälle.

## Ausführung und Integrität

Die Referenz lief in der tatsächlichen 3D-Slicer-App 5.10.0 (Git a2b6d08; Download-Revision 34045), mit realem N4-CLI, unveränderten vier überprüften Extension-Quelldateien und dem identischen veröffentlichten ONNX-Checkpoint. Die Original-Compose-Ergebnisse wurden zusätzlich unverändert nachgespielt und exakt verglichen; die aufgezeichneten Einzelrichtungen reproduzierten jeweils den tatsächlichen Original-Median exakt.

Slicer: Python 3.12.10, NumPy 2.0.2, Torch 2.5.1+cpu, MONAI 1.5.1, ONNX Runtime 1.20.1 und SimpleITK 2.5.2rc2.dev6. Headless: Python 3.12.16, NumPy 2.1.3, SimpleITK 2.4 und ONNX Runtime 1.20.1. Die erste numerische Abweichung liegt in allen fünf Fällen bei N4. Das lokalisiert die erste beobachtete Differenz, beweist aber keine isolierte kausale Erklärung jeder späteren Rundungsabweichung.

Alle sechs Original-Artefaktarchive wurden gegen Provider-SHA256 und Bytezahl geprüft. Zusätzlich wurden sämtliche internen Dateien gestreamt gehasht, ZIP-CRC geprüft, verpflichtende Float32-Stufenheader kontrolliert und die Complete-/Quellidentitätsgates geprüft. Große Arrays wurden für den Vergleich nicht auf Disk entpackt.

## Grenzen der Entscheidung

Es wurde keine nachträgliche PASS-Toleranz definiert. Der maschinenlesbare Status bleibt `NOT_ADJUDICATED_NO_DECLARED_TOLERANCES`. Die hier vollständig dokumentierten Abweichungen können eine begründete Entscheidung über eine einheitliche historische Headless-Neuberechnung stützen. Sie ersetzen weder eine vollständige 162-Fall-Prüfung aller Ausgaben noch eine klinische oder diagnostische Validierung. Eine eng reproduzierte Pipeline kann weiterhin schlechte CT-Genauigkeit haben.

## Bindende Quelldateien und Prüfsummen

- 1BA001: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/run_48045647681/A1_slicer_vs_headless_descriptive.json`
  SHA256: `ae519c28e27ada5506fff07e5627149cac07d8bedd1238fce97dfb3e3009ed6d`
- 1BB002: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/run_48047622481/B1_slicer_vs_headless_descriptive.json`
  SHA256: `e81d6a40114c5b8faeb9b3f63571fcb188b358f189fd0e594ef0d5ecd25ef465`
- 1BC001: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/run_48047622481/C1_slicer_vs_headless_descriptive.json`
  SHA256: `14fb8f4492640ed0541fe99b9a5a631d1db8bea800fd8dd43390fd606ccf5a09`
- 1BB152: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/run_48047622481/B152_slicer_vs_headless_descriptive.json`
  SHA256: `d7a800cfc0073a0024339b3172e2a9eed8d7593e20a209b72e63925490242850`
- 1BC022: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/run_48047622481/C022_slicer_vs_headless_descriptive.json`
  SHA256: `20e135cb539a0d1535938ed386ac54f93953f6fc029df4ee7f5449d2daea1f51`

A1/A2-Wiederholungsbericht: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/run_48047622481/A1_A2_repeatability_descriptive.json`
SHA256: `ab72976e5b06918ceaf2001715f4a698bde57f425ac92758177344a5f23444ba`

Gemeinsamer JSON-Bericht: `/workspace/scratch/732472b592e8/strengthening_20261208/results/slicer_reference/Technical_Reference_Comparison_20261208.json`
SHA256: `91b480ddc87d4f621da18eeeafea7a761d32f24da2fc604caf5047abcd26de66`
