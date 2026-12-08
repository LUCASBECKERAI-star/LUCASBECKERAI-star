# Softwareprüfung vom 8. Dezember 2026

Ausgeführt: `python3 -m unittest -v test_regional_qa`

Ergebnis: **16 Tests bestanden**, 0 Fehler, 0 fehlgeschlagene Assertions. Laufzeit laut unittest: 0,536 Sekunden.

Umgebung: Python-Laufzeit der aktuellen Arbeitsumgebung; NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0.

Geprüft wurden insbesondere:

- Unveränderte Runtime-Features bei veränderten Referenz-CT-Werten.
- Ablehnung eingeschleuster CT-Merkmalspalten und CT-Zielspalten als Modellinput.
- Unveränderte Held-out-Vorhersagen und Fitparameter nach Änderung der Held-out-Zielwerte.
- Unveränderte Imputation, Skalierung und Regressionsparameter nach Änderung der Held-out-Merkmale.
- Exakte, überlappungsfreie Zuordnung der Grenzen −200, 200 und 500 HU.
- Fehler bei nichtfiniten Eingangsvolumina/Masken, unzulässigen Featurewerten und fehlenden Zielwerten.
- Fehler bei doppelten, ausgelassenen oder anders einem Zentrum zugeordneten Fällen.
- Korrekte Behandlung strukturell fehlender regionaler Merkmale mit Training-only-Imputation.
- Protokollierte Nullfüllung bei vollständig fehlender Trainingsspalte.
- Feste Nichtnegativitätsregel unter Erhalt der rohen Regressionsvorhersagen.
- Vollständige Fall-/Foldzählung, explizite Ausweisung sämtlicher Foldfehler bei fehlenden Trainingszentren.
- Beibehaltung der Zentrumgewichte und Paarung beim patientenweisen Bootstrap.
- Gesamter Analyseablauf mit 5.000 Bootstrap-Wiederholungen und allen vorab im Code festgelegten Vergleichen.

**Diese Tests verwenden ausschließlich kleine künstliche Software-Testdaten. Es wurden damit keine neuen Patientenresultate berechnet und keine Verbesserung der sCT-Qualität oder klinische Validierung nachgewiesen.** Die temporären Testresultate werden nach Testende entfernt.
