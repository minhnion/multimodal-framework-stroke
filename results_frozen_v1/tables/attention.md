# Cross-attention analysis (fold 0 test rows)

Attention of the tabular query over the text tokens, averaged over heads.

## Attention mass per text segment

| Group | n | [CLS] | clinical tokens | radiology tokens | [SEP] tokens | entropy |
|---|---:|---:|---:|---:|---:|---:|
| stroke, radiology present | 929 | 0.000 | 0.461 | 0.539 | 0.000 | 2.41 |
| stroke, radiology absent | 172 | 0.000 | 0.997 | 0.003 | 0.000 | 2.41 |
| non-stroke, radiology present | 2,610 | 0.000 | 0.667 | 0.333 | 0.000 | 2.45 |
| non-stroke, radiology absent | 9,295 | 0.000 | 0.996 | 0.004 | 0.000 | 2.76 |

Radiology tokens of rows without a report are the placeholder 'radiology: no radiology report'.

## Words with the most attention, stroke rows (total attention / rows)

| Word | attention per row | rows with word |
|---|---:|---:|
| hemorrhage | 0.1193 | 4,270 |
| stroke | 0.1068 | 1,149 |
| intraparenchymal | 0.0952 | 869 |
| cta | 0.0609 | 2,150 |
| mca | 0.0481 | 847 |
| dural | 0.0305 | 305 |
| subarachnoid | 0.0291 | 882 |
| seizure | 0.0241 | 217 |
| subdural | 0.0204 | 288 |
| fall | 0.0198 | 218 |
| droop | 0.0162 | 257 |
| bleed | 0.0135 | 381 |
| infarct | 0.0123 | 886 |
| status | 0.0113 | 753 |
| pca | 0.0105 | 104 |
| pain | 0.0092 | 819 |
| vertigo | 0.0087 | 142 |
| weakness | 0.0086 | 1,009 |
| dyspnea | 0.0084 | 91 |
| hemorrhagic | 0.0074 | 376 |
| fracture | 0.0069 | 481 |
| arrest | 0.0057 | 74 |
| aneurysm | 0.0053 | 1,171 |
| headache | 0.0050 | 757 |
| aphasia | 0.0048 | 245 |
| epilepticus | 0.0047 | 20 |
| breath | 0.0047 | 161 |
| infarcts | 0.0047 | 274 |
| mass | 0.0042 | 1,580 |
| brain | 0.0036 | 659 |

## Words with the most attention, non-stroke rows (total attention / rows)

| Word | attention per row | rows with word |
|---|---:|---:|
| dyspnea | 0.0662 | 4,700 |
| pain | 0.0483 | 23,046 |
| fall | 0.0282 | 2,413 |
| breath | 0.0245 | 5,009 |
| seizure | 0.0189 | 1,962 |
| hypotension | 0.0174 | 1,809 |
| subdural | 0.0166 | 2,413 |
| status | 0.0145 | 5,459 |
| fracture | 0.0145 | 4,380 |
| stroke | 0.0117 | 1,296 |
| vomiting | 0.0096 | 4,080 |
| bleed | 0.0096 | 1,737 |
| rca | 0.0091 | 1,233 |
| distress | 0.0088 | 873 |
| cta | 0.0086 | 2,193 |
| aneurysm | 0.0085 | 2,158 |
| failure | 0.0082 | 2,762 |
| arrest | 0.0076 | 985 |
| hemorrhage | 0.0072 | 6,393 |
| hematemesis | 0.0064 | 658 |
| intubation | 0.0063 | 1,163 |
| syncope | 0.0062 | 1,432 |
| orthopnea | 0.0061 | 1,247 |
| stenosis | 0.0056 | 4,297 |
| intubated | 0.0054 | 2,604 |
| shock | 0.0050 | 688 |
| intraparenchymal | 0.0050 | 520 |
| hematoma | 0.0046 | 3,028 |
| hypotensive | 0.0046 | 1,089 |
| surgical | 0.0046 | 3,189 |

## Case studies

Cases where the Strokeformer baseline (threshold 0.479) is wrong and the cross-attention model (threshold 0.750) is right; the largest probability change is shown. Counts in fold 0 test: stroke missed by Strokeformer but caught (SBP >= 160): 113; false alarms of Strokeformer suppressed: 841.

### case1 missed by tabular

hadm_id 24475713, stroke=1 (ich), age 68, SBP max 160, HR max 98, GCS verbal min 5.0, radiology report present. Strokeformer p=0.086, cross-attention p=0.991.

Most attended words (attention averaged over heads, in text order): 'headache' 0.036, 'reconstruction' 0.076, 'wound' 0.021, 'hemorrhage' 0.339, 'shift' 0.014, 'hemorrhage' 0.015, 'intraparenchymal' 0.182, 'hemorrhage' 0.035, 'intraparenchymal' 0.031, 'hemorrhage' 0.014, 'intraparenchymal' 0.081, 'hemorrhages' 0.025

Attention on clinical tokens 0.537, radiology tokens 0.463.

<details><summary>model input text</summary>

```
clinical: chief complaint: mental status changes and headache history of present illness: initial presentation to neurosurgery: pt is a[MASK] who was found to be a little confused today at his rehab facility. he was at rehab recovering from abdominal wall reconstruction 10 days ago. he currently has a vac over his abdominal wound. he has been on coumadin and heparin at this facility for treatment of dvt and pe. his inr today is 1.6. ct head at osh showed right posterior parietal hemorrhage measuring 5mm with no report of midline shift. he did not receive ffp, vit k or any other agents for reversal of his inr and was noted to be hypertensive on arrival with sbp in the 250's. he currently complains of headache and denies weakness/numbness of extremities, word finding difficulty or facial weakness. initial neurology fellow's hpi: mr.[MASK] is a[MASK], l-handed man with a history of hypertension, dvt/pe on warfarin and heparin, and multiple abdominal surgeries who was transferred to[MASK] from a rehab facility yesterday ([MASK] ) with headache and confusion. ct revealed a right fronto-parietal hemorrhage. the patient reports that the headache started shortly after his operation on[MASK], which took place at[MASK] he was transferred to a rehab facility from[MASK]. he describes the headache as encompassing his entire head, it was associated with nausea, but no vomiting. the patient also describes confusion, specifically having difficulty remembering what happened on a day-to-day basis. he reports having seen "little furry things," brown and orange in color, which sometimes looked like sunflowers. he knew they weren't real and thought they must be "blood clots" in his eyes. a ct was performed at[MASK], which revealed a 5mm r posterior parietal hemorrhage with no midline shift. he received no ffp or vitamin k at the osh and was found to be hypertensive on arrival to[MASK] with sbp in the 250s, inr of 1.8, and ptt of 27.7. the patient currently denies numbness of the face or extremities, but reports that he's felt somewhat weak and clumsy over the past few days, with trouble, for example, in opening his mobile phone. he also reports that his speech is slower than usual, with difficulty putting his thoughts into words. he denies headache currently and reports that his memory has improved, but that he still can't clearly remember the events of the past month[SEP]radiology: examination: ct head w/o contrast indication:[MASK] man with known intracranial hemorrhage. comparison: no prior studies available for comparison. findings: there is a large right frontoparietal intraparenchymal hemorrhage measuring 5.2 x 3.5 cm, with surrounding white matter edema. mass effect on the right lateral ventricle and effacement of the right frontoparietal sulci is noted. no significant shift of midline structures is present. there is no evidence of herniation. no other foci of hemorrhage are detected. the visualized paranasal sinuses are clear. minimal fluid is present within bilateral mastoid air cells. impression: large right frontoparietal intraparenchymal hemorrhage with surrounding edema and mass effect. no significant shift of midline structures. an underlying mass lesion cannot be excluded. mri is pending for further evaluation. examination: mr head w & w/o contrast; mra brain w/o contrast mri and mra brain clinical history: right parietal bleed and surrounding edema. comparison: ct head[MASK]. findings: there is a right parietal lobe mass showing heterogenous signal with several small areas of t1 hyperintensity with hypointense rims. the lesion exhibits surrounding vasogenic edema and mild effacement of the posterior horn of the right lateral ventricle. there is minimal distortion of the midline to the left. appearances are probably due to a recent acute hemorrhage on a background of chronic hemorrhage. the hematoma measures 5.4 x 3.8 cm and is not significantly changed in size since the recent ct study. there are multiple foci of smaller hemorrhage
```
</details>

### case2 false alarm suppressed

hadm_id 21806899, stroke=0 (none), age 91, SBP max 157, HR max 88, GCS verbal min 1.0, radiology report absent. Strokeformer p=0.974, cross-attention p=0.012.

Most attended words (attention averaged over heads, in text order): 'tolerate' 0.104, 'po' 0.018, 'unresectable' 0.010, 'adenocarcinoma' 0.042, 'stent' 0.062, 'tolerate' 0.036, 'duodenal' 0.008, 'stent' 0.197, 'emphysema' 0.406, 'tear' 0.012, 'junction' 0.007, 'stent' 0.039

Attention on clinical tokens 1.000, radiology tokens 0.000.

<details><summary>model input text</summary>

```
clinical: chief complaint: inability to tolerate po history of present illness:[MASK] with unresectable pancreatic adenocarcinoma with previous biliary stent placement with persistent inability to tolerate po s/p egd with duodenal stent placement for palliation with post-op nausea in pacu, vomiting with sudden onset of facial swelling/upper chest sc emphysema concerning for perforation. thoracic surgery was consulted, on endoscopic evaluation found a 2.5cm tear near the ge junction; placed endoscopic clips as well as covered metal stent. he was also noted to have a right basilar ptx, possibly[MASK] a pleural tear from forceful vomiting vs ruptured bleb given his emphysematous lung changes. the patient remained intubated, sedated in the ficu, transfered to the sicu for further management under the thoracic surgery service. now extubated, stable. past medical history: unresectable pancreatic cancer, hyperlipidemia, htn, copd, asthma, gerd, cad, stable angina psh: appendectomy/cholecystectomy[SEP]radiology: no radiology report
```
</details>

