# trading-station-RNN
trading-station-RNN

## Wendepunkt-Harness (`src/pivot_harness/`)

CNN-Harness für Wendepunkte (Pivot Low / Pivot High / keiner) auf OHLCV-Daten mit
RSI, Stochastik, MACD, Pivot-Points, RMA, Supertrend, Parabolic SAR, Bollinger-Bändern und OBV.

```bash
PYTHONPATH=src python -m pivot_harness --data data/<datei>.h5 --objective f1 \
    --trials 8 --folds 4 --output-dir models/runs
```

- `--objective`: `accuracy | precision | recall | f1 | iou | map | roc_auc`. Das Ziel steuert die
  Hyperparametersuche (Random Search) ausschließlich auf den **Validierungsdaten** je Fold.
- Je Fold (expandierendes Fenster, chronologisch, mit Embargo `sequence_length + pivot_right`):
  Scaler nur auf Trainingsbars → Suche → Schwellen je Klasse (max. F1, Validierung) → der
  Gewinner wird einmalig auf dem Testblock bewertet. Baseline: logistische Regression.
- Label: Bar `t` ist Pivot, wenn der Pivot nach `pivot_right` Folgebars bestätigt wird. Das
  Label schaut also nach vorn, das Eingabefenster nie.
- Alle Metriken sind Makro-Mittel über die Pivot-Klassen (ohne „none“); IoU = TP/(TP+FP+FN)
  je Bar, mAP = Mittel der Average Precision. `accuracy` umfasst alle Klassen und wird mit der
  Mehrheitsklassen-Accuracy verglichen.
- `--output-dir` schreibt ein JSON mit Konfiguration, Daten-Hash, Versionen, Seeds und allen
  Ergebnissen. Tests: `pytest tests/test_pivot_harness.py`.
