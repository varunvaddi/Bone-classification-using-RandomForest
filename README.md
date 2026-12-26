# Body part classification with Random Forest

Undergraduate project: a random forest that identifies which body part a medical image shows (chest, elbow, finger, hand, head, shoulder or wrist). It does not detect fractures and is not for medical use.

**[Try the live app](https://bone-classification-rf.streamlit.app/)** (the first load can take a few minutes)

[![Screenshot of the body part classifier app](docs/app.png)](https://bone-classification-rf.streamlit.app/)

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How it works
Each image is resized to 32×32 and its pixel values are fed to a 200-tree random forest. The app trains at startup from the saved features (`X.txt.npy`, `Y.txt.npy`), which takes a few seconds.

## Results
| Evaluation on 216 images | Accuracy |
|---|---|
| 80/20 split (44 test images) | 84% |
| 5-fold cross-validation | 87% |
| 5-fold, near-copies kept in the same fold | 80–84% |

`BoneClassification.py` is the original desktop (Tkinter) version.
