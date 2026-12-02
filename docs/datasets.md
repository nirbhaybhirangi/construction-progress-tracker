# Datasets and labelling

No dataset or trained weights are included in this repository. The demo runs on **synthetic**
images (`data/sample/synthetic_site_A`). To train the stage classifier and the element detector
you need labelled photographs. This page lists what was checked to exist and how to prepare data.
Always read a dataset's own licence and terms before you use or redistribute it.

## Element detection (YOLOv8)

### SODA: Site Object Detection dAtaset

- Paper: R. Duan, H. Deng, M. Tian, Y. Deng, J. Lin, "SODA: A large-scale open site object
  detection dataset for deep learning in construction", *Automation in Construction* 142 (2022)
  104499, doi:10.1016/j.autcon.2022.104499 (reference [7] of our paper). Preprint:
  arXiv:2202.09554.
- Content: 19,846 images from real construction sites with 286,201 boxes, Pascal VOC format.
- 15 classes in four groups (Table 2 of the preprint):
  - workers: `person`, `helmet`, `vest`
  - materials: `board`, `wood`, `rebar`, `brick`, `scaffold`
  - machines: `handcart`, `cutter`, `ebox`, `hopper`, `hook`
  - layout: `fence`, `slogan`
- Access: the preprint's Data Availability section gives a direct download link,
  `https://scut-scet-academic.oss-cn-guangzhou.aliyuncs.com/SODA/2022.2/VOCv1.zip`.
- Licence: not stated for the dataset in the preprint. Ask the authors before any commercial use
  or redistribution.
- Fit for this project: SODA covers **rebar, brick and scaffold** but has **no wall, slab or
  column** classes. Use it for those three classes and label structural elements yourself.

Convert it to YOLO labels, keeping only the classes used here:

```bash
python scripts/voc_to_yolo.py --annotations datasets/SODA/Annotations \
    --out datasets/construction_elements/labels/all --map scaffold=scaffolding
```

### Roboflow Universe

[Roboflow Universe](https://universe.roboflow.com) hosts many community construction datasets.
A search in December 2026 listed projects whose descriptions mention columns, walls, beams,
slabs, formwork and scaffolding. Class lists, image counts, quality and licences vary from project
to project and were **not verified** here. Before you use one:

1. open the project page and check the licence (many are CC BY 4.0, some are not);
2. check that the class names match `configs/detector_data.yaml`, or remap them;
3. export in "YOLOv8" format and point `path:` in the data YAML to the export.

### Your own photos (recommended)

Public datasets rarely show the same site over time. For the comparison rules you need repeated
captures from roughly the same viewpoint, which you will usually collect yourself (phone, fixed
camera or drone, as in the paper). Label them with the semi-automatic loop below.

## Semi-automatic labelling (paper Section III)

1. Label a small seed set by hand (a few hundred boxes) in [CVAT](https://www.cvat.ai) or
   [Roboflow](https://roboflow.com).
2. Fine-tune a first model: `python scripts/train_detector.py --data <your data.yaml>`.
3. Pre-label the remaining images with it:

   ```bash
   python scripts/prelabel.py --images datasets/raw/site_photos \
       --weights runs/detector/train/weights/best.pt --out datasets/prelabels --conf 0.3
   ```

4. Import images plus `datasets/prelabels` (YOLO 1.1 layout with `classes.txt`) into CVAT or
   Roboflow, correct every box, export, and retrain. Repeat until the corrections are small.

A COCO-pretrained `yolov8n.pt` knows no construction elements, so step 2 must come before
pre-labelling.

## Stage classification (VGG16 / ResNet50)

The paper found no public dataset with stage-wise labels (foundation, framework, brickwork,
plastering, finishing) and proposes collecting one. Arrange images as:

```text
datasets/stages/<site_id>/<stage>/<image>.jpg
```

then:

```bash
python scripts/build_manifest.py --root datasets/stages --out datasets/stages/manifest.csv
python scripts/split_dataset.py --manifest datasets/stages/manifest.csv   # 70/15/15 by site
python scripts/augment_dataset.py --manifest datasets/stages/manifest.csv \
    --root datasets/stages --out-root datasets/stages_aug --copies 2         # optional
python scripts/train_classifier.py --manifest datasets/stages_aug/manifest.csv \
    --root datasets/stages_aug --arch vgg16 resnet50 --epochs 15
```

The split keeps every site in exactly one of train, val and test, so photos of the same building
cannot leak from training into evaluation.

GAN-based synthesis to balance rare stages (paper eq. 1) is on the roadmap and not implemented.
