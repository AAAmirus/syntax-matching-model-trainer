<div align="center">

# Syntax Matching Model Trainer

Lightweight workbench for fine-tuning, evaluating, and testing Transformer models on string-matching tasks.

![Python](https://img.shields.io/badge/Python-3.10+-111111?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-111111?style=flat-square&logo=streamlit&logoColor=FF4B4B)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-111111?style=flat-square&logo=huggingface&logoColor=FFD21E)
![License](https://img.shields.io/badge/License-MIT-111111?style=flat-square)

<br/>

<img width="1348" height="866" alt="model-registry" src="https://github.com/user-attachments/assets/50caa39a-fb74-40f6-bda7-0b92a5c3824f" />

</div>

---

## Overview

**Syntax Matching Model Trainer** provides a clean, end-to-end UI to train and manage text-matching models (such as mapping supplier nomenclature to internal catalog items) without leaving the browser.

### Core Modules

| Module | Description |
| :--- | :--- |
| **Model Registry** | Browse versioned checkpoints with key metrics (`ROC-AUC`, `PR-AUC`, `F1`, `Accuracy`, optimal `Threshold`) alongside ROC/PR curves, confusion matrices, automated tests, and training dynamics. |
| **Inference Playground** | Run instant side-by-side string comparisons (*Supplier* vs. *Catalog*) against any registered model version. |
| **Train New Model** | Search and select base encoders directly from Hugging Face (e.g., `cointegrated/rubert-tiny2`), set version metadata, upload a CSV dataset, and launch fine-tuning. |

---

## Quick Start

Requires **Python 3.10+**. On the first run, `run.py` automatically creates a local `.venv` and installs dependencies from `requirements.txt`.

```bash
git clone https://github.com/AAAmirus/syntax-matching-model-trainer.git
cd syntax-matching-model-trainer

python run.py        # Windows
python3 run.py       # Linux / macOS
```

### Launch Options

| Command | Description |
| :--- | :--- |
| `python run.py` | **Production mode** — uses isolated `.venv`, disables file watcher, and hides dev toolbar. |
| `python run.py --dev` | **Development mode** — runs via Poetry with live reload enabled. |
| `python run.py --server.port 8502` | Pass any standard Streamlit CLI flags directly. |

> **Tip:** You can also launch the app via `start.bat` (Windows) or `./start.sh` (Linux / macOS).

---

## Dataset Format

Upload a `.csv` file (up to 200 MB) in the **Train New Model** tab with paired strings and a binary match label:

```csv
string_1,string_2,label
"Michelin Pilot Sport 4 225/45 R17","MICHELIN Pilot Sport 4 225/45R17 94Y",1
"Michelin Pilot Sport 4 225/45 R17","Continental ContiSportContact 5 225/45 R17",0
```

---

## Interface

<details>
<summary>Inference Playground & Training View</summary>

<br/>

**Inference Playground**
<img width="1373" height="575" alt="inference-playground" src="https://github.com/user-attachments/assets/84272726-c0cc-42ee-bd5f-4f69e1d9e5e5" />


**Train New Model**
<img width="1790" height="2240" alt="train-new-model" src="https://github.com/user-attachments/assets/e600b60c-4920-4938-a605-dfe3200491ee" />

</details>

---

## License

Distributed under the [MIT License](LICENSE).