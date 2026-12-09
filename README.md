# Multi-Region Bone Fracture Detection (Team C13)

Pipeline: X-ray -> Resize/Normalize -> DnCNN -> CLAHE -> ConvNeXt + Swin -> Feature Fusion -> Normal/Fractured -> Grad-CAM + location -> Streamlit

## Files
| File | What it does |
|---|---|
| config.py | All paths and settings |
| dncnn.py | Trains the DnCNN denoiser (adds noise, learns to remove it) |
| preprocess.py | Resize, normalize, DnCNN, CLAHE; saves cleaned dataset |
| dataset.py | Data loaders + augmentation |
| model.py | ConvNeXt + Swin fusion model, Grad-CAM, fracture box |
| train.py | Training (--arch fusion / convnext / swin) |
| evaluate.py | Accuracy, precision, recall, F1, AUC, confusion matrix, ROC, curves |
| compare.py | Comparison table vs base paper |
| app.py | Streamlit web app |

## Step 1: Train on Kaggle (free GPU)
1. kaggle.com -> New Notebook -> Settings: Accelerator = GPU T4, Internet = On.
2. Add Input -> search "fracture multi-region x-ray data" (bmadushanirodrigo) -> Add.
3. Upload this folder as a Kaggle Dataset (or paste each file with %%writefile), then in a cell:
```
!cp -r /kaggle/input/<your-code-dataset>/* /kaggle/working/ && cd /kaggle/working
!pip install -q timm seaborn
```
4. Check the data path printed by `!ls /kaggle/input/fracture-multi-region-x-ray-data/*/*` and fix RAW_DATA_DIR in config.py if needed.
5. Run in order:
```
!python dncnn.py
!python preprocess.py
!python train.py --arch convnext
!python train.py --arch swin
!python train.py --arch fusion
!python evaluate.py --arch convnext
!python evaluate.py --arch swin
!python evaluate.py --arch fusion
!python compare.py
```
6. Download from /kaggle/working/outputs: dncnn.pth, best_fusion.pth, and all PNG plots (for your report).

Fusion training takes roughly 3-6 min per epoch on a T4 (estimate). Cut EPOCHS in config.py if short on time.

## Step 2: Run the app on your laptop
```
pip install -r requirements.txt
mkdir outputs   # put dncnn.pth and best_fusion.pth here
streamlit run app.py
```
Open http://localhost:8501, upload an X-ray, see result, confidence, heatmap, download report.

## Notes for the review
- Fracture location = box around the strongest Grad-CAM region (approximate, no box labels in dataset).
- Bone region is chosen by the user in the app, since the dataset has no region labels. Future work: train a region classifier on MURA.
- Known issue: some images in this Kaggle dataset are corrupted; preprocess.py skips unreadable files.
