# ROSE

Train a linear classifier on frozen ROSE ViT-L/16 features or predict classes for
individual images. Each image yields 2,048 features by concatenating the final
CLS token with the mean of the final patch tokens.

## Setup

Use Python 3.11 and run the following from the repository root.

```bash
python -m pip install -r requirements.txt
```

Place the separately distributed ROSE backbone at `weights/teacher_checkpoint.pth`
or pass `--weights PATH` to either command. The loader accepts the original
consolidated `teacher` checkpoint or its ViT-L/16 backbone state dict. The script
uses one CUDA device when available and otherwise runs on CPU. Use `--device cpu`
to select CPU explicitly.

## Train

Arrange your images in class folders. Use the same class names in every split.
The test split is optional.

```text
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

For the original HAM10K layout, put `HAM.csv` in `data/` or `data/ssl_data/`
and the images in `data/ssl_data/HAM/<image_id>.jpg`. The CSV needs an
`image_id` (or `isic_id`) column and a `dx` label column. This layout uses
the original 70/20/10 image split with NumPy seed 42. Keep the CSV row order
unchanged to reproduce the split.

```bash
python linear.py train --data data --batch-size 16 --head linear.pth
```

By default, training runs for 80 epochs of 20 batches each. The heads share
features and use SGD with cosine annealing. To train a single head, pass
`--lr 0.02` to replace the learning-rate grid. Each base rate scales by
`batch_size / 256`. Training saves the head with the best validation accuracy
and its class names to `linear.pth`, then reports test accuracy if available.

## Predict

Use the same backbone and the saved linear head. Each output line is a JSON
object with the image path, predicted class and per-class softmax scores.

```bash
python linear.py predict --head linear.pth image.jpg
```

For an original seven-class HAM10K multi-head checkpoint, select the classifier
by name. The example uses the head from the original ROSE demo.

```bash
python linear.py predict --head checkpoint.pth --ham-key classifier_1_blocks_avgpool_True_lr_0_04000 image.jpg
```

The dataset will be made publicly available upon acceptance of the associated
paper. The model and linear evaluation code are adapted from DINOv3 under the
[DINOv3 License](LICENSE.md).
