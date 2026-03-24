# Inference | Airborne Object Recognition Challenge

- **작성자**: Lakhindar Pal
- **작성일**: N/A
- **추천수**: 0
- **Public Score**: N/A
- **원본 URL**: https://www.kaggle.com/code/lakhindarpal/inference-airborne-object-recognition-challenge

---

```python
# Install the packages directly from attached downloader notebook
!pip install --no-index --find-links="/kaggle/input/notebooks/lakhindarpal/my-offline-packages/packages" sahi ultralytics opencv-python
```

```python
import os
import cv2
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

TEST_DIR = '/kaggle/input/competitions/leonardo-airborne-object-recognition-challenge/test'
MODEL_PATH = '/kaggle/input/notebooks/lakhindarpal/training-airborne-object-recognition-challenge/leonardo_training/yolo26m_sprint/weights/best.pt'

ID2CLASS = {
    0: 'Aircraft', 1: 'Helicopter', 2: 'Drone', 
    3: 'GroundVehicle', 4: 'Ship', 5: 'Human', 6: 'Obstacle'
}
```

```python
def run_inference():
    model = AutoDetectionModel.from_pretrained(
        model_type='ultralytics', 
        model_path=MODEL_PATH,
        confidence_threshold=0.15, 
        device="cuda:0"
    )
    
    test_images = sorted(Path(TEST_DIR).glob("*.png"))
    results = []
    
    for img_path in tqdm(test_images):
        img_id = img_path.stem
        img = cv2.imread(str(img_path))
        if img is None: continue
        orig_h, orig_w = img.shape[:2]
        
        result = get_sliced_prediction(
            str(img_path),
            model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=True, 
            postprocess_type="NMS",     
            postprocess_match_metric="IOS", 
            postprocess_match_threshold=0.5
        )
        
        preds = []
        for obj in result.object_prediction_list:
            cls_name = ID2CLASS.get(obj.category.id, 'Obstacle')
            conf = float(obj.score.value)
            
            bbox = obj.bbox
            x1_rel = max(0.0, min(1.0, bbox.minx / orig_w))
            y1_rel = max(0.0, min(1.0, bbox.miny / orig_h))
            x2_rel = max(0.0, min(1.0, bbox.maxx / orig_w))
            y2_rel = max(0.0, min(1.0, bbox.maxy / orig_h))
            
            preds.append((cls_name, conf, x1_rel, y1_rel, x2_rel, y2_rel))
            
        if not preds:
            pred_str = "None 1 -1 -1 -1 -1"
        else:
            preds = sorted(preds, key=lambda x: -x[1])[:300]
            pred_str = " ".join([f"{l} {c:.4f} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f}" for l, c, x1, y1, x2, y2 in preds])
            
        results.append({"ImageId": img_id, "PredictionString": pred_str})
        
    return results, test_images
```

```python
results, test_images = run_inference()

sub_df = pd.DataFrame(results)

missing = set([p.stem for p in test_images]) - set(sub_df["ImageId"])
if missing:
    missing_df = pd.DataFrame([{"ImageId": i, "PredictionString": "None 1 -1 -1 -1 -1"} for i in missing])
    sub_df = pd.concat([sub_df, missing_df], ignore_index=True)
    
sub_df.to_csv('submission.csv', index=False)
```

```python
pd.read_csv("/kaggle/working/submission.csv")
```

---

## 댓글

수집 불가 (Kaggle 공식 API가 댓글 조회를 미지원)
