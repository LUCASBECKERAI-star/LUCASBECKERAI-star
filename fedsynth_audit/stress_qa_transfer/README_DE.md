# Unveränderter LOCO-QA-Transfer auf Stress18

**Vorbereitet, noch nicht auf zukünftigen Ergebnissen ausgeführt.** Dieses getrennte Paket verändert keinen laufenden Full162-, Trainings- oder Stress18-Code. Es enthält keine Fit-Operation und startet keine Inferenz. Die Festlegung vor dem zukünftigen 18er-Lauf und die bereits bekannten drei Pilotfälle sind in `PROTOCOL_20261208.md` und `protocol.json` dokumentiert.

## Sind die bisherigen Modelle vollständig erhalten?

Ja. Der geprüfte bestehende Trainer exportiert für jeden Ziel-/Modell-/Zentrum-Fold in `fold_models.json` die vollständigen Trainings-IDs, Feature-Reihenfolge, Trainingsmedian, Imputationsmediane, Mittelwerte und Skalen nach `log1p`, Ridge-Koeffizienten und Intercept sowie die feste Clippingregel. Das konstante Modell benötigt ausschließlich seinen Trainingsmedian. Damit sind alle **24 Modelle = zwei Ziele × vier Modellarten × drei ausgelassene Zentren** ohne erneutes Training anwendbar.

Die Rechenfolge bleibt unverändert:

```text
Strukturell fehlende Features → ursprünglicher Trainingsmedian
→ log1p → ursprüngliche Trainingsstandardisierung
→ ursprüngliche Ridge-Koeffizienten und Intercept
→ max(0, rohe Vorhersage)
```

Die CT-Zielspalten werden erst zur Fehlerauswertung verwendet. `models.predict_rows` greift ausschließlich auf die festgelegten Feature-Spalten zu. Jeder Fall verwendet immer den Fold, der sein gesamtes Zentrum aus dem Training ausschließt. Die tatsächlichen Trainings-IDs werden gegen die ursprüngliche 162er-Zuordnung geprüft.

## Erforderliche spätere Eingaben

Es werden ausschließlich diese drei kleinen, vollständig abgeschlossenen Ergebnis-ZIPs aus **Run 48052835411, Commit `0554b00d366e793efa07aa96951c7b15a0b60b01`** akzeptiert:

| Rolle | Exakter Actions-Artefaktname |
|---|---|
| Primäraggregation | `fedsynth162-exact-cohort-aggregate` |
| Alle ursprünglichen QA-Folds | `fedsynth162-fixed-regional-qa` |
| Vollständige Stress18-Aggregation | `fedsynthstress18-exact-cohort-aggregate` |

Die Dateien können später über den bestehenden GitHub-Connector abgeholt werden. Pro exaktem Namen liefert `fetch_workflow_run_artifacts` die originale Provider-Metadatenzeile; `download_workflow_artifact` liefert die autorisierte Downloadreferenz. Die drei echten Metadatenzeilen werden unverändert als `{"artifacts": [...]}` in eine Inventardatei übernommen. Zukunfts-IDs oder Zukunfts-Hashes werden hier nicht vorweggenommen.

Der Auswerter benötigt bereits lokal vorliegende ZIPs und führt selbst keinen Netzwerkzugriff aus. Er prüft Provider-SHA256 und Bytezahl, Repository, tatsächliche Run-ID und Commit sowie sämtliche internen Prüfsummen und Member-CRC. Er extrahiert keine großen Bilddateien. Ein selbst erstelltes oder geändertes Inventar ist kein Ersatz für authentische Provider-Metadaten.

Weitere Gates verlangen den vollständigen 162er-Identitätsindex, die genau gebundenen Fitting-Eingänge, 24 erfolgreiche Folds, den ursprünglichen Trainer-/Extractor-Hash und den vollständigen 18×10-Stressstatus. Alle 1.296 ursprünglichen LOCO-Vorhersagen werden aus den gespeicherten Parametern nachgerechnet. Zulässig sind lediglich die vorab dokumentierten Software-Rundungsgrenzen von absolut 1e−8 HU und relativ 1e−10. Eine Überschreitung stoppt den Transfer; die Grenzen werden nicht automatisch verändert und sind keine klinischen oder statistischen Schwellen.

## Späterer Offline-Aufruf

Der produktive Transfer benötigt NumPy und die vom unveränderten Kontrastmodul importierte SciPy-Version, jedoch kein scikit-learn. Die Softwaretests verwenden zusätzlich die bereits vorhandenen Originalklassen zum reinen Parameter-/Predict-Vergleich; auch dort wird nichts gefittet.

```bash
python -m pip install -r fedsynth_audit/stress_qa_transfer/requirements.txt

python fedsynth_audit/stress_qa_transfer/evaluate.py \
  --inventory input/provider_artifacts.json \
  --primary-zip input/fedsynth162-exact-cohort-aggregate.zip \
  --qa-zip input/fedsynth162-fixed-regional-qa.zip \
  --stress-zip input/fedsynthstress18-exact-cohort-aggregate.zip \
  --primary-manifest fedsynth_audit/protocol/primary_162_frozen.csv \
  --stress-manifest fedsynth_audit/protocol/stress_18_frozen.csv \
  --out results/stress18_frozen_QA_transfer
```

Dies ist eine Aufrufvorlage. Die drei zukünftigen Ergebnisartefakte wurden für dieses Vorbereitungspaket nicht erzeugt oder ausgewertet. Das Ausgabeziel muss neu sein; vorhandene Ergebnisse werden nicht überschrieben.

## Vollständige Ausgaben

- **1.440 Vorhersagezeilen:** 18 Fälle × zehn Arme × zwei Ziele × vier Modelle, mit roher und begrenzter Vorhersage, tatsächlichem Ziel, signiertem/absolutem QA-Vorhersagefehler und Änderung gegenüber der eigenen ungestörten Stress-Baseline.
- **2.736 Fall-Kontrast-Zeilen:** alle 19 vorhandenen Stresskontraste für beobachtete und vorhergesagte Fehlergrößen. Die bestehende Kontrastfunktion wird unverändert aufgerufen; ihre algebraischen Gewichte werden zusätzlich dokumentiert.
- **Getrennte vollständige Tabellen** für die zwölf Primärüberlappungsfälle und die sechs zusätzlichen Sensitivitätsfälle. Alle sechs zusätzlichen Fälle stammen aus Zentrum C; das wird nicht als neue Primärkohorte behandelt.
- **Deskriptive Zusammenfassungen** mit erwarteter und definierter Fallzahl, Mittelwert, Median und bei Vorhersagefehlern RMSE. Undefinierte Ziele bleiben als explizite leere Werte mit vollständigen Fallzeilen erhalten.
- **1.296 Parameter-Replay-Zeilen** als Nachweis, dass die gespeicherten Modelle ihre ursprünglichen LOCO-Vorhersagen numerisch reproduzieren.
- Alle angewandten Fold-Parameter, die unveränderte kleine Stress-Featuretabelle, ursprüngliche QA-Provenienz, Provider-Metadaten, Protokoll und vollständiger Prüfsummenbericht.

Es werden keine neuen Fits, Kalibrierungen, Signifikanztests, Bootstrapintervalle, Features oder Auswahlregeln eingeführt. Die gemeinsamen 18er-Ergebnisse sind eine Sensitivitätsauswertung. Sie belegen weder eine klinische CT-Gleichwertigkeit noch eine unabhängige Validierung des Synthesemodells.

## Isolation und Quellen-Freeze

Alle neuen Dateien liegen ausschließlich unter `stress_qa_transfer/`. `source_files_sha256.json` bindet die Dateien dieses Pakets; `protocol.json` bindet zusätzlich die tatsächlich verwendeten unveränderten Trainer-, Feature- und Kontrastquellen. Die Freigabesnapshots des laufenden Full162- und Stress18-Auftrags werden nicht angepasst.

Die sieben gezielten Tests prüfen Parameter-/Clippinggleichheit zur ursprünglichen Predict-Methode ohne Fit, Unabhängigkeit von CT-Zielen, Zentrumsausschluss, vollständige Parameter/Folds, vollständige Zeilen/Kontraste sowie Provider- und Dateiintegrität. Alle verwendeten kleinen Metadaten- und Zahlenfixtures sind ausdrücklich Softwaretests; sie sind keine Fälle oder Studienergebnisse.
