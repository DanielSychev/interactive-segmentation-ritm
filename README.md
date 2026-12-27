# Interactive Segmentation with HRNet-W18

A click-guided object segmentation model built in PyTorch. The model updates a mask after each positive or negative click, using the previous prediction as input to the next pass.

## Results

The final checkpoint was evaluated locally on all 345 images in the public DAVIS benchmark with simulated corrective clicks. Inference uses a 320 × 480 input and averages the original and horizontally flipped predictions.

| Metric | Mean IoU |
| --- | ---: |
| IoU after 1 click | 0.4024 |
| IoU after 2 clicks | 0.7640 |
| **IoU after 3 clicks** | **0.8464** |

## Model

- ImageNet-pretrained HRNet-W18 backbone with a separate input path for click maps and the previous mask.
- An OCR-inspired context head produces foreground logits.
- Training uses normalized focal loss, simulated corrective clicks, and BF16 mixed precision on CUDA.

The iterative mask-guidance approach is based on [Reviving Iterative Training with Mask Guidance for Interactive Segmentation (RITM)](https://arxiv.org/abs/2102.06583). The evaluation harness and data helpers come from the course starter project.

## Run inference

Install the dependencies with Python 3.11. To use the example, place a checkpoint produced by the training command below next to `solution.py` and name it `checkpoint.pt`.

```bash
python -m pip install -r requirements.txt
```

```python
import cv2
import torch

from solution import ISModel, Predictor
from utils.clicker import Click, Clicker

bgr = cv2.imread("image.jpg")
image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
device = torch.device("cpu")
model = ISModel().restore_from_checkpoint("checkpoint.pt", device).eval()
predictor = Predictor(model, device)
predictor.set_input_image(image)

clicker = Clicker()
# Replace these row and column coordinates with a point inside your object.
clicker.add_click(Click(is_positive=True, coords=(image.shape[0] // 2, image.shape[1] // 2)))
with torch.inference_mode():
    probability = predictor.get_prediction(clicker)

cv2.imwrite("mask.png", (probability > model.pred_thr).astype("uint8") * 255)
```

To reproduce the benchmark, put the course's public DAVIS images and masks under `public_tests/00_test_davis_input/imgs/` and `public_tests/00_test_davis_input/masks/`, with matching filename stems. Then run `python run.py public_tests` from the repository root. The evaluator writes the IoU after the third click for each image and saves prediction visualizations.

## Train

Training uses the course's prepared COCO+LVIS split. Place the files under `COCO_LVIS/{train,val}/`, with an `images/` directory, a `masks/` directory, and `hannotation.pickle` in each split. Use a CUDA GPU with BF16 support and run `python -u solution.py`. The default configuration trains for 25 epochs and saves the latest checkpoint to `experiments/checkpoints/last_checkpoint.pt`.
