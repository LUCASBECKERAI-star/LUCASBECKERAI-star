# Echter 3D-Slicer-Referenzlauf auf einer CPU-Maschine

**Aktueller Ausführungsstand:** Der echte CPU-Workflow wurde inzwischen durch den koordinierenden Arbeitslauf gestartet. Im ersten Run `48040784646` bestanden die Originaldaten-, Checkpoint-, Binary- und Installationsgates. Die reale Slicer-App startete und importierte die benötigten Pakete; sie stoppte vor der N4-Probe an einer falsch zugeordneten Revisionskennung. Die belegte Korrektur ist unten dokumentiert. **Ein erfolgreicher N4- oder vollständiger Referenzlauf liegt aus diesem ersten Versuch noch nicht vor.**

Im zweiten Run `48042320478` bestand die echte App-/N4-Softwareprobe. Die reale N4-Korrektur von `1BA001` und die zehn Vorverarbeitungsstufen wurden ausgeführt und gespeichert. Danach brach der originale, nur die Anzeige betreffende Zweig `showAllFiles=False` mit `AttributeError: RemoveAllViewIDs` ab; diese Methode ist in der verwendeten Slicer-API nicht vorhanden. Vor ONNX-Inferenz wurde gestoppt. Der Exporter verwendet jetzt den originalen Default `showAllFiles=True`, unveränderten Upstreamcode und unveränderte numerische Tensoren. Der Parameter wird ausdrücklich im Manifest protokolliert. Der nächste Workflow führt zunächst **nur A1** aus, damit der vollständige Pfad gelingt, bevor Wiederholungen und weitere Fälle gestartet werden.

## Festgelegte Referenzumgebung

Wir legen für diese neue technische Gegenprobe Slicer **5.10.0, Revision 34045, Linux-Build vom 10.11.2025** fest. Das ist bewusst ein identifizierbarer Referenzbuild, keine Behauptung über die unbekannte historische Slicer-Installation und keine Behauptung, es sei die neueste Slicer-Version.

Die Downloadseiten-Kennung `34045` ist von `slicer.app.repositoryRevision` zu unterscheiden: Im echten SHA512-geprüften Build liefert diese App-Eigenschaft `a2b6d08`. Das ist der primär bestätigte [Releasecommit `a2b6d082be04274a849884fbb1e85634a9df90fb`](https://github.com/Slicer/Slicer/commit/a2b6d082be04274a849884fbb1e85634a9df90fb), Commitnachricht „ENH: Slicer 5.10.0“ vom 10.11.2025. Die korrigierte App-Prüfung verlangt genau diesen Kurzcommit; das Identitätsgate wird nicht entfernt oder durch einen beliebigen Versionsstring ersetzt. Die Binary-SHA512 bleibt unverändert.

Offizielle Quelle: [Downloadseite für Slicer 5.10](https://download.slicer.org/?version=5.10), eingesehen am 08.12.2026. Der dort verlinkte Linuxdownload lautet:

```
https://download.slicer.org/bitstream/6911b598ac7b1c95e7934427
```

Die dort veröffentlichte SHA512-Prüfsumme:

```
2ea56b6f0c027fa73c832b23c34948e69b1b5124edf337a35f6a062f5cb78e7feb792c11bc02a4986f26e458ddfd954b00255953018bf6cc7d73834aba9f0267
```

Das Vorbereitungsprogramm prüft diese Prüfsumme, bevor irgendeine Datei aus dem Download ausgeführt wird. Bei Abweichung gibt es keinen automatischen Wechsel auf „latest“ oder einen anderen Mirror. Im ersten echten Run wurde die Archivprüfsumme erfolgreich gemessen und mit diesem Sollwert abgeglichen; `runtime_provenance/runtime.json` im Ergebnisartefakt bewahrt die gemessene Istprüfsumme auf. Der danach aufgetretene Revisionsfehler ist oben beschrieben.

## Python- und Modellkompatibilität

| Komponente | Festlegung / Beobachtung | Umgang |
|---|---|---|
| Slicer-Python | 3.12.10 im offiziellen v5.10.0-CMake-Quellstand | Laufzeit muss dies selbst bestätigen |
| Slicer-NumPy | 2.0.2 im offiziellen v5.10.0-SuperBuild | Stockversion beibehalten, kein Upgrade |
| Slicer-SimpleITK | Slicer-Fork-Commit `a2adada325e7b6b88d9d66187694611844ed51e8`, kommentiert als v2.5.2-basiert | Nicht per pip ersetzen; tatsächliche Laufzeitversion erfassen |
| Slicer-ITK | Slicer-Fork-Commit `e5dd69339bf0c436db3650eadd3c2a940c330b77`, kommentiert als v5.4.4-basiert | Echtes mitgeliefertes N4-CLI verwenden |
| Torch | Neu festgelegt: 2.5.1+cpu | Offizieller CPU-Wheelindex; CPython-3.12-Linux-Wheel beobachtet |
| MONAI | Neu festgelegt: 1.5.1 | Dessen deklarierte Anforderungen sind Torch ≥2.4.1 und NumPy ≥1.24,<3.0 |
| ONNX Runtime | 1.20.1 | Offizieller CPython-3.12-Linux-Wheel vorhanden; nur CPU-Provider verwenden |

Diese Anforderungen passen formal zusammen. **Ein formaler Abhängigkeitsabgleich ersetzt keinen Import-/ABI-Test im realen Slicer-Prozess.** Genau dafür gibt es die nachfolgende App-Probe. Slicers vorhandene SimpleITK-/ITK-/VTK-Installation wird nicht mit dem historischen Headless-Requirementsfile überschrieben. Das historische Headless-SimpleITK 2.4 und Slicers mitgelieferter N4-Pfad sind getrennte Umgebungen; mögliche numerische Unterschiede werden gemessen.

Primärquellen:

- [Slicer v5.10.0: Python-Festlegung](https://github.com/Slicer/Slicer/blob/v5.10.0/CMakeLists.txt)
- [Slicer v5.10.0: NumPy](https://github.com/Slicer/Slicer/blob/v5.10.0/SuperBuild/External_python-numpy.cmake)
- [Slicer v5.10.0: SimpleITK](https://github.com/Slicer/Slicer/blob/v5.10.0/SuperBuild/External_SimpleITK.cmake)
- [Slicer v5.10.0: ITK](https://github.com/Slicer/Slicer/blob/v5.10.0/SuperBuild/External_ITK.cmake)
- [MONAI 1.5.1: Anforderungen](https://github.com/Project-MONAI/MONAI/blob/1.5.1/requirements.txt)
- [PyTorch: offizielle ältere Versionen / CPU-Installation](https://docs.pytorch.org/get-started/previous-versions/)
- [PyTorch: offizieller CPU-Wheelindex](https://download.pytorch.org/whl/cpu/torch/)
- [ONNX Runtime 1.20.1: originale Release-Wheels](https://pypi.org/project/onnxruntime/1.20.1/)

## Warum das ein echter Slicer-Lauf ist

`PythonSlicer` wird ausschließlich zum Installieren der Pakete in der isolierten Slicer-Installation genutzt. Die eigentliche Referenz läuft über den **echten Slicer-Anwendungslauncher** mit `--no-main-window --python-script`. Dort müssen `slicer.app`, die MRML-Szene und das echte `n4itkbiasfieldcorrection`-Modul vorhanden sein. Ein gewöhnliches `python` mit einem Paket namens „slicer“ wird nicht akzeptiert.

Dieser Unterschied ist in der [offiziellen Python-FAQ](https://slicer.readthedocs.io/en/v5.12.0/developer_guide/python_faq.html) beschrieben: PythonSlicer allein stellt die laufende Anwendung, Szene und geladenen Module nicht bereit; `--python-script` im Slicer-Anwendungsprozess dagegen schon. Die Flags `--testing`, `--ignore-slicerrc` und `--disable-settings` wurden zusätzlich im [v5.10.0-Optionsquellcode](https://github.com/Slicer/Slicer/blob/v5.10.0/Base/QTCore/qSlicerCoreCommandOptions.cxx) geprüft. `--testing` verhindert, dass die persönliche Slicer-Konfiguration oder Startup-Datei in die Referenzmessung hineinwirkt.

Der ModalityConverter wird am festgelegten offiziellen Commit ausgecheckt. Seine Python-Moduldateien werden über Slicers zusätzlichen Modulpfad geladen. Vor jeder App-Probe und jedem Fall werden die vier Quellhashes gegen den vorhandenen Prüfstand verglichen. Der originale `runInference`-Code bleibt unverändert. Damit ist kein zweites Ersatzmodell und keine reine CLI-Nachimplementierung nötig.

## Vorbereiten auf Ubuntu 22.04

Die Slicer-Systembibliotheken sind aus der [offiziellen Installationsdokumentation](https://slicer.readthedocs.io/en/latest/user_guide/getting_started.html) übernommen. Xvfb/Xauth und Mesa ergänzen die geplante Anzeige ohne physischen Bildschirm. Diese konkrete Kombination muss die App-Probe noch bestehen.

```bash
sudo apt-get update
sudo apt-get install -y \
  libglu1-mesa libpulse-mainloop-glib0 libnss3 libasound2 \
  qt5dxcb-plugin libsm6 libgl1-mesa-dri xvfb xauth git ca-certificates
```

Auf Ubuntu 24.04 heißt das Audiopaket laut Slicer-Dokumentation `libasound2t64`. Das vorbereitete Ziel bleibt Ubuntu 22.04 x86_64; `ubuntu-latest` soll keine unbemerkte Betriebssystemänderung erzeugen.

Zuerst nur den Plan anzeigen:

```bash
python3 prepare_runtime.py --workdir /absolute/new/slicer_runtime
```

Dann die lokale, dedizierte Installation tatsächlich aufbauen:

```bash
python3 prepare_runtime.py --workdir /absolute/new/slicer_runtime --execute
```

`--execute` startet keinen GitHub-Job und mietet keine Maschine. Es lädt und installiert auf genau der Maschine, auf der der Befehl ausgeführt wird. Bestehende Installationsverzeichnisse werden nicht überschrieben. Bibliotheksinstallationen und `pip check` werden protokolliert; `runtime.json` und `slicer_pip_freeze.txt` halten den tatsächlich aufgebauten Stand fest. Systempakete werden nicht automatisch per sudo installiert.

## App-Probe vor jedem Forschungslauf

```bash
python3 launch_slicer.py \
  --runtime /absolute/new/slicer_runtime/runtime.json \
  --out /absolute/results/slicer_preflight \
  --preflight
```

Die Probe startet die reale Slicer-Anwendung unter einem lokalen Xvfb. Sie prüft Versionen, vier Quellenhashes, Torch↔NumPy↔MONAI-Interoperabilität und den echten N4-CLI-Aufruf an einem kleinen **künstlichen Software-Prüfarray**. Dieses Array wird nie als Studienfall oder sCT-Demonstration ausgegeben. Ein erfolgreicher Status wäre nur `REAL_SLICER_APP_PREFLIGHT_PASSED_NO_PATIENT_RESULTS`.

Wenn dieser Schritt scheitert, wird kein Headless-Ersatz als Slicer-Ergebnis bezeichnet. Dann den vollständigen Fehlerbericht auswerten oder den unten beschriebenen Desktop-Handoff nutzen. Keine Installation mit `--no-deps`, keine Änderung des Slicer-Core und kein Umgehen fehlgeschlagener Hash-/Versionsprüfungen, um einen erfolgreichen Status zu erzwingen.

## Reale Gegenprobe

```bash
python3 launch_slicer.py \
  --runtime /absolute/new/slicer_runtime/runtime.json \
  --out /absolute/results/slicer_case_1BA001_run1 \
  --case-dir /absolute/data/brain/1BA001 \
  --model /absolute/models/fedsynthct_lietal_t1w_brain.onnx
```

Die eigentlichen Stufen liegen unter `out/trace/`. Ein zweiter Lauf desselben Falls verwendet einen neuen Ausgabepfad. Danach können die beiden Slicer-Traces zur Wiederholbarkeit und anschließend Slicer gegen Headless mit dem vorhandenen `compare_stages.py` verglichen werden. Eine GPU ist hierfür weder angefordert noch notwendig; der ONNX-Provider wird ausdrücklich auf CPU gesetzt.

## Ressourcen und GitHub-Runner

**Planungsannahme, nicht gemessener Spitzenbedarf:** jeweils ein Fall pro Prozess/Job; mindestens 8 GB RAM, 16 GB bevorzugt, mindestens 12 GiB freier Platz für Installation plus begrenzte Falltraces. Für mehrere vollständige Wiederholungen und unkomprimierte Zwischenvolumina mehr Plattenplatz vorsehen. Der Prepare-Schritt überprüft 12 GiB freien Platz; reale Spitzenwerte sollten im ersten Pilotjob erfasst werden. Die komplette 14-GB-SynthRAD-Quelldatei gehört nicht zusätzlich in diesen knappen Job; nur die bereits korrekt beschafften ausgewählten Originalfälle werden bereitgestellt.

Die aktuelle [GitHub-Runnerdokumentation](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) nennt für öffentliche Repositories auf üblichen Linux-x64-Runnern 4 CPU/16 GB RAM/14 GB SSD, für private Repositories 2 CPU/8 GB RAM/14 GB SSD. Der Diskplatz ist daher eher knapp als die fehlende GPU. Ein Job pro Fall und frühzeitiger Ergebnisexport ist sinnvoll. Preis- und Berechtigungsfragen des konkreten Repositories bleiben beim koordinierenden Arbeitslauf; dieses Paket startet keine Jobs und enthält keine Tokens.

## Startfertiger Workflow für die inzwischen wiederhergestellten Originale

Nach der erfolgreichen Wiederbeschaffung wurde `fedsynth-slicer-parity.yml` ergänzt. Die dafür verwendeten Artefaktnamen und Run-IDs sind vorgegeben, und die neun enthaltenen NIfTI-Dateien sowie der Checkpoint wurden lokal gegen ihre tatsächlichen gehashten Bytes geprüft. Der Workflow ist vorbereitet, **nicht durch dieses Paket gestartet**.

Deployment in einem gemeinsamen Commit auf `fedsynth-methods-audit-20261208`:

1. Den gesamten übergeordneten Ordner `parity_stress` in das Repository nach `fedsynth_audit/parity_stress` übernehmen.
2. Zusätzlich `slicer_cpu_runner/fedsynth-slicer-parity.yml` nach `.github/workflows/fedsynth-slicer-parity.yml` kopieren. Nur ein Push dieses Workflowpfades löst die automatische Ausführung aus; `workflow_dispatch` ist zusätzlich vorhanden.

Der Workflow liest mit dem regulären `${{ github.token }}` und `actions: read` genau diese vorhandenen Artefakte:

| Inhalt | Run-ID | Artefakt |
|---|---:|---|
| Alle neun Originaldateien der drei öffentlichen Pilotfälle | 48038771192 | `fedsynth-pilot-originals-retry-20261208` |
| Unveränderter veröffentlichter ONNX-Checkpoint | 48037436019 | `fedsynth-li-released-checkpoint-20261208` |

`verify_job_inputs.py` prüft alle neun fest eingebetteten SHA256-Werte und Dateigrößen sowie den vollständigen Restoration-Status, bevor Slicer vorbereitet wird. Es findet kein erneuter Daten- oder Modelldownload von Zenodo oder dem Modellrelease statt.

Die Matrix umfasst `1BA001` zweimal in getrennten frischen Prozessen/Jobs sowie `1BB002` und `1BC001` jeweils einmal. Jeder Job verwendet Ubuntu 22.04, maximal 60 Minuten, zwei angeforderte Rechenthreads, keinen GPU-Provider und eine eigene Runtime. Höchstens zwei Matrixjobs laufen gleichzeitig. Das ist eine technische Wiederholbarkeits-/Referenzprüfung mit drei bereits bekannten echten Pilotfällen; die vier Läufe sind keine vier unabhängigen Studienfälle.

Die Artefakte heißen `fedsynth-real-slicer-<Fall>-repeat<N>-20261208`. Sie enthalten die vollständigen verlustfreien float32-Stufenarrays, Eingangs- und Quellhashes, tatsächliche Paketversionen, CLI-Probe, Run-Provenienz und Logs. Bei einem regulären Schrittfehler werden auch unvollständige Stufen erhalten. Der Fallprozess wird nach 45 Minuten mit seiner gesamten Prozessgruppe beendet, damit während Hashing/Upload kein Kindprozess die Dateien verändert. Ein harter Abbruch des gesamten GitHub-Jobs kann den abschließenden Upload trotzdem verhindern.

Der Workflow liefert keine voreingestellte positive Paritätsentscheidung. Zuerst werden die beiden A-Traces zur Wiederholbarkeit und anschließend Slicer gegen die unabhängigen Headless-Traces verglichen. Ohne vorab begründete und deklarierte Toleranzpolitik bleibt der Vergleich ausdrücklich `NOT_ADJUDICATED_NO_DECLARED_TOLERANCES`.

## Kleinster externer Handoff, falls der CPU-Runner scheitert

Qian oder ein Teammitglied mit einer funktionierenden echten Slicer-Installation benötigt nur:

1. den festgelegten Slicer-Build oder die exakte Dokumentation eines anderen Builds;
2. den gepinnten ModalityConverter-Quellstand und passende Python-Abhängigkeiten;
3. exakt dieselben MRI-/Masken-Dateien und den gehashten ONNX-Checkpoint;
4. den vorhandenen `slicer_export.export_case(...)`-Aufruf aus dem übergeordneten README.

Zurückkommen müssen `manifest.json` plus alle darin gehashten Stufenarrays, Slicer-/Python-/MONAI-/Torch-/ORT-Versionen und der vollständige Fehler-/Laufbericht. Zunächst ein Fall zweimal, danach je ein Fall der weiteren Zentren sowie ein tatsächlich resizeter Fall. Die Parameter oder Modellversion dürfen nicht nach sichtbarer Ergebnisgüte verändert werden. Ein allein erfolgreiches N4-CLI-Ergebnis ist eine Teilprüfung und ersetzt nicht den vollständigen Original-`runInference`-Vergleich.
