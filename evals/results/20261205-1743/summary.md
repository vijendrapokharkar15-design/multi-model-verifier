## Results by mode

| Metric | single | audited | full |
|---|---|---|---|
| Questions | 40 | 40 | 40 |
| Accuracy | 100.0% | 100.0% | 98.8% |
| Correct / partial / incorrect | 40 / 0 / 0 | 40 / 0 / 0 | 39 / 1 / 0 |
| Errors | 0 | 0 | 0 |
| Avg cost per question | $0.0010 | $0.0010 | $0.0029 |
| Cost per correct answer | $0.0010 | $0.0010 | $0.0030 |
| Avg time | 1.2s | 1.6s | 7.0s |
| Audit pass rate | - | 100.0% | 97.5% |
| Auditor caught wrong answers | - | - | 100.0% |
| Auditor false alarms | - | 0.0% | 0.0% |
| Avg revisions | - | 0 | 0.03 |
| Fallback model calls | 0 | 0 | 0 |

## Accuracy by category

| Category | single | audited | full |
|---|---|---|---|
| factual | 100.0% | 100.0% | 100.0% |
| false_premise | 100.0% | 100.0% | 91.7% |
| math | 100.0% | 100.0% | 100.0% |
| misconception | 100.0% | 100.0% | 100.0% |
| multi_hop | 100.0% | 100.0% | 100.0% |

## Changes compared with single model

- **audited** fixed: none; broke: none
- **full** fixed: none; broke: p05
