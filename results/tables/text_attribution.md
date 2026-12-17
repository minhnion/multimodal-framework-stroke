# Text attribution and deletion test (E12)

MM-Trans (seed 0), 13,006 fold-0 test rows. Integrated Gradients on the frozen token states, tabular input fixed, baseline = the store's mean token state at every position, 32 midpoint steps; a token's value is the sum over dimensions. Attention: rollout from the fusion [CLS] through the joint layers. Deletion: the top k candidate tokens (all text tokens but [CLS] and [SEP]) are masked out of attention; IG ranks tokens toward the model's own decision at its validation threshold (no label used); random deletion is averaged over 3 draws. Units: logit.

## Completeness of Integrated Gradients

|Σ IG − (z(x) − z(baseline))|: median 0.0010, 95th percentile 0.0960; relative to |z(x) − z(baseline)|: median 0.0017, 95th percentile 0.0322. Rollout forward pass vs model logit: max gap 2.6e-05.

## Comprehensiveness and AUC after deletion

Comprehensiveness: mean over rows of d · (z_full − z_deleted), d = +1 when the model predicts stroke, −1 otherwise; 95% CI from patient-level bootstrap. Higher means the deleted tokens carried more of the decision.

| Strategy | k | Comprehensiveness (95% CI) | Test AUC after deletion | ΔAUC vs full text |
|---|---:|---|---:|---:|
| ig | 1 | +0.176 (+0.169 to +0.183) | 0.9522 | +0.0004 |
| attention | 1 | +0.026 (+0.018 to +0.033) | 0.9509 | -0.0009 |
| random | 1 | -0.000 (-0.000 to +0.000) | 0.9518 | +0.0000 |
| ig | 5 | +0.548 (+0.534 to +0.565) | 0.9436 | -0.0082 |
| attention | 5 | +0.065 (+0.052 to +0.077) | 0.9479 | -0.0039 |
| random | 5 | -0.000 (-0.001 to +0.000) | 0.9517 | -0.0001 |
| ig | 10 | +0.809 (+0.788 to +0.831) | 0.9281 | -0.0237 |
| attention | 10 | +0.126 (+0.110 to +0.143) | 0.9417 | -0.0102 |
| random | 10 | -0.001 (-0.002 to -0.000) | 0.9517 | -0.0001 |
| ig | 20 | +1.081 (+1.055 to +1.109) | 0.8990 | -0.0528 |
| attention | 20 | +0.221 (+0.200 to +0.242) | 0.9330 | -0.0189 |
| random | 20 | -0.002 (-0.004 to -0.000) | 0.9519 | +0.0001 |

| Difference | k | Δ comprehensiveness (95% CI) |
|---|---:|---|
| ig − random | 1 | +0.176 (+0.170 to +0.183) |
| ig − random | 5 | +0.549 (+0.534 to +0.565) |
| ig − random | 10 | +0.810 (+0.790 to +0.832) |
| ig − random | 20 | +1.083 (+1.058 to +1.111) |
| attention − random | 1 | +0.026 (+0.018 to +0.033) |
| attention − random | 5 | +0.065 (+0.053 to +0.078) |
| attention − random | 10 | +0.127 (+0.112 to +0.144) |
| attention − random | 20 | +0.223 (+0.203 to +0.244) |
| ig − attention | 1 | +0.150 (+0.144 to +0.157) |
| ig − attention | 5 | +0.484 (+0.471 to +0.498) |
| ig − attention | 10 | +0.682 (+0.665 to +0.701) |
| ig − attention | 20 | +0.860 (+0.838 to +0.885) |

Integrated Gradients is faithful by the protocol's criterion (comprehensiveness CI above random deletion at every k).

## Share of |IG| on the radiology tokens

| Class | Text | n | mean share |
|---|---|---:|---:|
| stroke | both streams | 901 | 0.633 |
| stroke | no radiology report | 172 | 0.002 |
| stroke | no clinical text | 28 | 1.000 |
| non-stroke | both streams | 2,515 | 0.472 |
| non-stroke | no radiology report | 9,295 | 0.002 |
| non-stroke | no clinical text | 95 | 1.000 |

## Words toward stroke in stroke rows

Total IG of the word over the stroke rows divided by their number (1,101); words in at least 50 rows.

| Word | IG per row | rows with the word | mean IG where present |
|---|---:|---:|---:|
| hemorrhage | +2.6937 | 911 | +3.2555 |
| stroke | +0.5574 | 457 | +1.3428 |
| weakness | +0.4700 | 493 | +1.0495 |
| hypodensity | +0.3393 | 261 | +1.4312 |
| iph | +0.3187 | 163 | +2.1524 |
| ventricle | +0.2986 | 413 | +0.7961 |
| droop | +0.2764 | 153 | +1.9891 |
| artery | +0.2739 | 531 | +0.5679 |
| sah | +0.2579 | 134 | +2.1194 |
| m1 | +0.2479 | 118 | +2.3135 |
| sided | +0.2258 | 447 | +0.5562 |
| headache | +0.2074 | 371 | +0.6154 |
| hemorrhagic | +0.1980 | 206 | +1.0580 |
| infarct | +0.1713 | 420 | +0.4491 |
| occlusion | +0.1445 | 452 | +0.3520 |
| cerebellar | +0.1395 | 183 | +0.8395 |
| slurred | +0.1374 | 128 | +1.1818 |
| infarction | +0.1182 | 463 | +0.2810 |
| m2 | +0.1176 | 88 | +1.4712 |
| subacute | +0.1150 | 134 | +0.9446 |

## Words against stroke in non-stroke rows

Total IG of the word over the non-stroke rows divided by their number (11,905); words in at least 50 rows.

| Word | IG per row | rows with the word | mean IG where present |
|---|---:|---:|---:|
| ra | -0.0715 | 2,956 | -0.2880 |
| fall | -0.0596 | 1,298 | -0.5469 |
| fracture | -0.0396 | 2,282 | -0.2065 |
| respiratory | -0.0331 | 1,287 | -0.3058 |
| fractures | -0.0246 | 627 | -0.4666 |
| pulmonary | -0.0191 | 2,224 | -0.1022 |
| ercp | -0.0165 | 364 | -0.5382 |
| arrest | -0.0155 | 442 | -0.4187 |
| t | -0.0155 | 2,283 | -0.0808 |
| hematoma | -0.0150 | 1,034 | -0.1723 |
| acute | -0.0149 | 4,107 | -0.0432 |
| subdural | -0.0144 | 616 | -0.2784 |
| o2 | -0.0137 | 1,725 | -0.0948 |
| seizures | -0.0134 | 647 | -0.2468 |
| sdh | -0.0123 | 313 | -0.4693 |
| blood | -0.0122 | 3,203 | -0.0454 |
| bipap | -0.0118 | 666 | -0.2114 |
| tube | -0.0113 | 962 | -0.1398 |
| sbp | -0.0110 | 882 | -0.1491 |
| 2l | -0.0110 | 1,316 | -0.0996 |
