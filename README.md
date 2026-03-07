# TGKTN

This project implements a **three-stage training pipeline** for multimodal sentiment detection:

1. **Teacher Model**: A RoBERTa-based text sentiment classifier that captures rich contextual semantic representations and serves as the knowledge source during training.  
2. **Student Model**: A ViT-based image sentiment classifier that learns enhanced visual sentiment representations through knowledge distillation from the teacher model.  
3. **Fusion Model**: A Feature Fusion Gating (FFG) module that dynamically integrates textual and visual features for joint multimodal sentiment classification.
---

## Requirements

- Python 3.8+
- PyTorch 1.10+
- Transformers
- scikit-learn

Install dependencies:

```bash
pip install torch transformers scikit-learn tqdm pillow pandas
```

---

## Data Preparation

### Data Format
The dataset should be stored as **JSON files**:

- `train.json`
- `dev.json`
- `test.json`

### Image Folder

All images should be placed in a `data/` folder at the same level as the JSON files.

Example directory structure:

```
10-flod-1/
│
├── train.json
├── dev.json
├── test.json
│
└── data/
    ├── 1.jpg
    ├── 2.jpg
    └── ...
```

---

## Modify Dataset Paths

In the following scripts:

- `teacher_senti.py`
- `student_senti.py`
- `fusion_senti.py`

Locate and modify the dataset path variables:

```python
train_annotation_file_path = "your_path/train.json"
valid_annotation_file_path = "your_path/dev.json"
test_annotation_file_path = "your_path/test.json"
```

Replace `"your_path"` with your actual dataset directory.

---

## Model Saving Path

Models are saved by default in:

```
./save_model/
```

Saved models:

| Model | File Name |
|------|------|
| Teacher Model | `teacher.bin` |
| Student Model | `total_student.bin` |
| Fusion Model | `total_fusion.bin` |

To change the saving location, modify the `save_path` variable in each script.

---

## Training Steps (Execute in Order)

### 1. Train Teacher Model

```bash
python teacher_senti.py
```


### 2. Train Student Model  
*(Requires a trained teacher model)*

```bash
python student_senti.py
```

### 3. Train Fusion Model  
*(Requires trained teacher and student models)*

```bash
python fusion_senti.py
```

The fusion model combines **text and image representations** using the **Feature Gating Fusion (FFG)** mechanism for final sentiment classification.

---

## Notes

- Ensure that the **teacher model is trained before the student model**.
- The **fusion model requires both teacher and student models**.
- Set the **dataset paths correctly** before running the scripts.
