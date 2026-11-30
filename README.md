# AdaptGuard: Continual-Learning IDS on CIC-IDS2017

A continual-learning network intrusion detection system on the CIC-IDS2017 dataset, built as a graduation project (FCIS, Ain Shams University, 2026-27).

## Credit

This project is **based on the code of SSF (Strategic Selection and Forgetting)** by Xinchen Zhang, Running Zhao, Zhihan Jiang, Handi Chen, Yulong Ding, Edith C.H. Ngai and Shuang-Hua Yang.

- Paper: "Continual Learning with Strategic Selection and Forgetting for Network Intrusion Detection" (IEEE INFOCOM 2025), arXiv:2412.16264
- Original code: https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting

All credit for the SSF method goes to the original authors.

## What is new in this repository

- Support for **CIC-IDS2017** (`--dataset cic`), using the 78 numeric features and a binary normal/attack label.
- A **day-based split** (`--dataset cicdays`): the model first learns from Monday-Wednesday, then receives Thursday-Friday as a stream of new data with unseen attacks.
- Data preparation scripts: `prepare_cic.py` and `prepare_cic_days.py` (they clean broken values, sample the data and shrink large values with a log).
- Adam optimizer for the CIC options.

## Dataset

Download CIC-IDS2017 (the MachineLearningCSV files) from the Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2017.html

Put the CSV files in a folder called `MachineLearningCVE`. The data is not stored in this repository because of its size.

Dataset reference: Sharafaldin, Lashkari and Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.

## How to run

```
pip install -r requirements.txt
python prepare_cic.py
python prepare_cic_days.py
python ssf.py --dataset cic
python ssf.py --dataset cicdays
```

## First results (5 seeds, default settings)

| Setup | Before updating | After updating |
|---|---|---|
| `cic` (random split) | about 96.5% | about 96.5% |
| `cicdays` (day-based split) | about 73% | about 94% |

## Citation of the original work

```
@inproceedings{zhang2025continual,
  title={Continual learning with strategic selection and forgetting for network intrusion detection},
  author={Zhang, Xinchen and Zhao, Running and Jiang, Zhihan and Chen, Handi and Ding, Yulong and Ngai, Edith CH and Yang, Shuang-Hua},
  booktitle={IEEE INFOCOM 2025-IEEE Conference on Computer Communications},
  pages={1--10},
  year={2025},
  organization={IEEE}
}
```