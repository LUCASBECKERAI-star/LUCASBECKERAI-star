# Fester Stress18-Lauf: vorbereitet, technisch gesperrt

Dieser getrennte Ausführungspfad verarbeitet genau die zuvor festgelegten 18 realen SynthRAD-Fälle. Er wurde nicht gestartet. Er erweitert die primäre 162er-Kohorte nicht, trainiert kein Synthese- oder QA-Modell und verändert keine Arme oder Auswertungsregionen.

## Feste Fallidentität

Die SHA256-geprüfte Datei `fedsynth_audit/protocol/stress_18_frozen.csv` enthält sechs Fälle je Zentrum. Zwölf Fälle gehören gleichzeitig zur primären 162er-Kohorte. Die sechs Fälle `1BC001`, `1BC004`, `1BC006`, `1BC007`, `1BC008`, `1BC009` sind ausschließlich zusätzliche Sensitivitätsfälle. Beide CSV-Dateien werden bei Auswahl, Verarbeitung und Aggregation geprüft.

Für die zwölf überlappenden Fälle werden die vollständigen und unveränderten Baseline-Artefakte aus dem erfolgreichen 162er-Lauf übernommen. Die zusätzlichen sechs Fälle werden ausdrücklich über einen separaten Stress18-Extraktor aus dem öffentlichen SynthRAD-Archiv beschafft. Der vorhandene Primär-Extraktor bleibt unverändert. Byte-Range-Lesen, ZIP-Member-CRC, gzip-CRC, NIfTI-Payload und Quellen-/Dateihashes werden geprüft; dies ersetzt keine vollständige Prüfsumme des 14,47-GB-Quellarchivs. Erstmals ermittelte Member-SHAs sind Erwerbsbelege, keine unabhängig publizierten Referenzhashes.

Die sechs zusätzlichen Baselines entstehen durch denselben `full162/run_compact_case.py`, dieselben archivierten Inferenzfunktionen, denselben Modell-Hash und dieselben zwei Threads unter Python 3.11. Der Parser akzeptiert zusätzliche Fälle nur im gesonderten Stress18-Pfad. Ihre Einträge gelangen nicht in das Primärmanifest.

## Wiederverwendbarer Aufruf nach vollständiger Primäraggregation

Zielpfad im Repository: `.github/workflows/fedsynth-stress18-preserved.yml`. Der Workflow unterstützt `workflow_call` mit einem erforderlichen String-Input `baseline_run_id`. Der aufrufende Full162-Workflow kann nach erfolgreicher `aggregate`-Stufe seine tatsächliche Run-ID übergeben. Er verwendet einen eigenen Concurrency-Namen, damit er den Aufrufer nicht blockiert.

Die folgende Ergänzung ist nur eine Aufrufvorlage. Sie wurde hier nicht in den Full162-Workflow eingefügt und darf erst nach konkreter Freigabe beider technischen Gates aktiviert werden:

```yaml
  stress18:
    needs: aggregate
    if: needs.aggregate.result == 'success'
    uses: ./.github/workflows/fedsynth-stress18-preserved.yml
    with:
      baseline_run_id: ${{ github.run_id }}
    permissions:
      contents: read
      actions: read
```

Beide Gate-Dateien müssen ausdrücklich freigegeben sein und exakt denselben gehashten Slicer-Review referenzieren. Zusätzlich bindet das Stress-Gate den geprüften Stress-Quellenstand. Ein bloßer geänderter Status ohne diesen Review und Quellenstand genügt nicht.

Im Modus `same_run_successful_aggregate` muss der Input mit der tatsächlichen aktuellen GitHub-Run-ID übereinstimmen. Erst nachdem der komplette Primär-Aggregationsbericht und der 162-Zeilen-Identitätsindex vorliegen, ermittelt der Plan-Job deren tatsächliche SHA256-Werte und erzeugt `upstream_binding.json`. Der Plan-Job veröffentlicht dessen SHA als Job-Ausgabe. Alle Folgejobs prüfen exakt diese Bindung erneut. So werden keine Hashes künftiger Ergebnisse vorausgesetzt oder erfunden. Für einen getrennten späteren Lauf gibt es alternativ `pinned_previous_run`; dann müssen konkrete Run-ID und beide bereits bekannten Ergebnis-SHAs im Review-Gate festliegen.

Der Stress18-Workflow hat keinen eigenständigen Push-Trigger. Er startet über den wiederverwendbaren Aufruf nach erfolgreicher Full162-Aggregation oder ausdrücklich über `workflow_dispatch`; auch dann bleibt der Plan-Job auf den isolierten Branch `fedsynth-methods-audit-20261208` beschränkt und prüft beide technischen Gates. Ein gemeinsamer Quellen- und Freigabe-Commit löst deshalb keinen zusätzlichen Stresslauf ohne fertige Primär-Baseline aus. Die technisch freigegebene Ausführung ist keine Manuskripteinreichung.

Offizielle Dokumentation zur Aufrufsyntax: [GitHub — Reuse workflows](https://docs.github.com/en/actions/how-tos/reuse-automations/reuse-workflows). Der relative Workflow-Aufruf verwendet denselben Commit wie der Aufrufer.

## Zehn unveränderte Arme und technische Baselinegrenze

Die Arme werden direkt aus der bestehenden Funktion `parity_stress/stress_conditions.py::condition_arrays` bezogen. Sie werden nacheinander erzeugt, um den RAM zu begrenzen. MRI-Normalisierung, Maskenwerte, CT und Auswertungs-ROI werden durch die Stressorchestrierung nicht geändert.

| Arm | Bedeutung der bestehenden Definition |
|---|---|
| `baseline` | Unveränderter Modellinput |
| `background_zero` | Nur exakter Maskenaußenraum auf null gesetzt |
| `noise_0.03`, `noise_0.06` | Festgelegter deterministischer Rauschstrom innerhalb der Maske |
| `blur_filter_only` | Bestehender Gaußfilter auf dem gesamten Würfel |
| `blur_filter_then_zero` | Derselbe Filter, danach Außenraum auf null |
| `blur_filter_restore_background` | Derselbe Filter, ursprünglicher Außenraum wiederhergestellt |
| `downup_filter_only` | Bestehendes Halbieren und Verdoppeln des gesamten Würfels |
| `downup_filter_then_zero` | Derselbe Vorgang, danach Außenraum auf null |
| `downup_filter_restore_background` | Derselbe Vorgang, ursprünglicher Außenraum wiederhergestellt |

Vor Freigabe der restlichen neun Arme wird die frisch berechnete Baseline gegen die akzeptierte Ausgangsdatei geprüft. Für jede der drei Ebenenvorhersagen und die Medianfusion gelten innerhalb derselben ursprünglichen `mask != 0`-ROI: mittlere absolute Differenz höchstens **0,01 HU**, maximale absolute Differenz höchstens **1,0 HU**. Inputhashes, ROI und die durch `mask == 1` aktivierten Slices müssen exakt übereinstimmen. Der Ausgabehintergrund muss exakt **−1024 HU** betragen.

Diese Grenzen wurden am 8. Dezember 2026 nach Kenntnis der Pilotdaten und vor dem zukünftigen Stress18-Lauf als technische Ingenieursgrenzen festgelegt. Sie sind weder klinisch validiert noch eine rückwirkende Slicer-Paritätswertung. Eine Überschreitung beendet die wissenschaftliche Freigabe des Falls; die bereits erzeugten echten Dateien bleiben erhalten. Es gibt keine automatische Toleranzanpassung und kein Entfernen des Falls, um den Gesamtlauf trotzdem als vollständig zu melden.

Die Referenz-CT-Gruppen bleiben die bisherigen disjunkten Intensitätsklassen. `CT < −200 HU` wird nicht als anatomische Luft bezeichnet. Die kombinierte Knochenregion verwendet `CT >= 200 HU` innerhalb derselben Originalmaske. Die technischen Stressoren sind keine validierten klinischen Scanner- oder Bewegungsmodelle.

## Erhaltene echte Daten und kleine QA-Transfertabelle

Je Arm enthält `arrays.npz` verlustfrei sieben float32-Arrays: tatsächlich verwendeten MRI-Input, drei Ebenenvorhersagen, Medianfusion, Ebenenspannweite und MAD. Der Worker liest jedes gespeicherte Array wieder aus und verlangt exakte Gleichheit. SHA256, Größe, Form und Datentyp sind im zugehörigen Armmanifest enthalten. Der unveränderte CT- und Maskeninput befindet sich in der separat erhaltenen Baseline-NPZ. Die Original-NIfTIs werden im Primärlauf beziehungsweise für die sechs Zusatzfälle im Stresslauf aufbewahrt.

Vor dem Upload werden alle großen Dateien erneut gegen ihre Erzeugerhashes geprüft. Je Fall werden die Baseline, zehn getrennte Arm-Artefakte und ein kleines Summary-Artefakt gespeichert. Für Zusatzfälle gibt es ein weiteres Originaldaten-Artefakt. Uploadfehler lassen den gesamten Falljob fehlschlagen. Teilresultate und Fehlerberichte werden trotzdem bewahrt. Es werden keine Bilder nacherzeugt, um fehlende Patienten zu ersetzen.

Zusätzlich wird die bestehende Funktion `regionalqa.regional_qa.runtime_features` ohne CT-Argument aufgerufen. Genau ihre zwölf festgelegten Merkmale werden zusammen mit `full_mae_hu` und `bone_mae_hu` exportiert. Die Ziele werden mit derselben bestehenden `metric_block`-Funktion berechnet und müssen exakt zu den entsprechenden unveränderten Stressendpunkten passen. Die vollständige Tabelle `runtime_features_targets.csv` hat **180 Zeilen**. Sie erlaubt später die Anwendung separat trainierter, unveränderter LOCO-QA-Modelle, ohne alle großen Armdateien erneut einzulesen. Hier werden keine Merkmale gewählt und keine Modelle angepasst. CT-freie Merkmale sind weiterhin an die Provenienz der gelieferten Maske gebunden; eine ausschließlich MRI-basierte Maskenerstellung ist damit nicht bewiesen.

## Vollständige Aggregation

Der Aggregator verlangt alle 18 Fälle, alle zehn Arme, genau **180 Armzeilen**, genau **342 Kontrastzeilen** und genau **180 QA-Merkmals-/Zielzeilen**. Die 19 bestehenden Kontraste je Fall enthalten jetzt ausdrücklich auch `noise_0.03_vs_baseline` und `noise_0.06_vs_baseline`. Alle Kontrastwerte werden aus den Armzeilen erneut berechnet. Fall-ID, Zentrum, Primär-/Zusatzrolle, Quellen, Modell, Baseline, Commit, Run, technische Freigabe und Quellen-Freeze müssen konsistent sein.

Die Ergebnisse werden getrennt für zwölf Primärüberlappungsfälle, sechs zusätzliche Sensitivitätsfälle und alle 18 als Sensitivitätsgruppe ausgegeben. Ein fehlender Arm, ein vertauschter Fall, eine geänderte ROI, eine verletzte Baselinegrenze oder ein fehlgeschlagenes großes Artefakt blockiert den vollständigen Status. Es werden keine Fälle stillschweigend entfernt. Deskriptive Statistiken nennen die erwartete und tatsächlich definierte Fallzahl je Endpunkt; leere regionale Endpunkte werden sichtbar beibehalten.

Der kleine Aggregator lädt die rund 21 GB Bildarrays nicht erneut. Seine Integritätsgrundlage sind die verlustfreien Rückleseprüfungen, die unmittelbar vor dem Upload wiederholten Dateihashes, erfolgreiche Uploadjobs und die erhaltenen vollständigen Arm-Artefakte. Das ist keine zusätzliche unabhängige Neuberechnung sämtlicher Bildmetriken.

## Ressourcen und Laufzeit

In den bereits abgeschlossenen 30 realen Pilotarmen benötigten die drei Ebeneninferenzen je Arm 140,2–198,4 Sekunden, Median 159,2 Sekunden. Die 30 komprimierten Arm-NPZs belegen zusammen 3.509.246.687 Bytes, einzeln etwa 103–133 MB. Bei ähnlicher Komprimierung sind für 180 Arme rund **21 GB**, zuzüglich Baselines, Originale und Metadaten, zu erwarten. Sieben unkomprimierte float32-Würfel benötigen 448 MiB je Arm; alle 180 unkomprimiert wären 78,75 GiB.

Es laufen höchstens zwei Falljobs gleichzeitig, jeweils mit zwei CPU-Threads und sequenziellen Armen. Ein Falljob hat 100 Minuten Timeout. Die reine gemessene Pilot-Inferenz entspräche ungefähr vier Stunden bei zwei parallelen Fällen; Downloads, sechs zusätzliche Baselines, Kompression und Uploads kommen hinzu. Vier bis sechs Stunden sind eine Planungsschätzung, keine Laufzeitgarantie. Kein kompletter Primärdatensatz und kein komplettes Stressarchiv muss gleichzeitig auf einen einzelnen Runner oder den lokalen knappen Workspace geladen werden.

## Quellen einfrieren und prüfen

```bash
# Im Repository, nach inhaltlicher Prüfung:
python fedsynth_audit/stress18/freeze_sources.py --repo .

# Im lokalen Vorbereitungsworkspace:
python strengthening_20261208/code/stress18/freeze_sources.py \
  --repo strengthening_20261208 --workspace-layout
```

Der Freeze enthält den Stresscode, diesen Workflow und genau die aufgerufenen gemeinsamen Abhängigkeiten. Er verändert weder Gate-Dateien noch Full162-Workflow oder QA-Trainer. Eine technische Freigabe verlangt die tatsächliche Prüfsumme dieses Snapshots; ein späterer Quellenwechsel muss vor einem neuen Lauf geprüft und dokumentiert werden. Softwaretests verwenden ausschließlich kleine eindeutig markierte technische Fixtures und werden nicht als Patienten- oder Inferenzdaten gezählt.
