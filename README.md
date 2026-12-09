# Strawberry runner segmentation with SAM labels

[![Two paths through the same training pool. The SAM-assisted path shows a detected runner and its SAM mask. The fully supervised path shows the same crop and its human mask. Both paths train YOLO11x-seg and use the same validation set.](docs/figures/runner-label-budget-pipeline-preview.png)](docs/figures/runner-label-budget-pipeline.png)

Computer vision research in agriculture is often limited by a shortage of labeled training data. To address this challenge, researchers have explored approaches such as generating synthetic images through simulation, using multiview imagery, and applying vision foundation models and vision-language models. In this study, we used the Segment Anything Model (SAM) to automate part of the labeling process. Using the publicly available [strawberry runner dataset](https://datadryad.org/dataset/doi%3A10.5061/dryad.bzkh189nw) released by Zhou et al. (2025), we examined how segmentation accuracy changed as SAM-generated masks replaced a larger share of the human-drawn masks used for training.

## Methods and materials

We used ground-based images (0.5 m) and drone images (5 m and 10 m above ground) from strawberry breeding trials at the University of Florida’s Gulf Coast Research and Education Center in Wimauma, Florida ([Zhou et al., 2025](https://doi.org/10.1016/j.atech.2025.101290)). We reserved 20% of each platform’s crops for the shared validation set (272 crops in total). For the first run, we kept human-drawn masks on 20% of the training images from each platform (217 images in total) and used SAM to label the other 869. For each SAM-assisted run, we trained a YOLO11x detector using bounding boxes derived from that run’s human masks. On the remaining training images, we kept predicted runner boxes with confidence scores above 0.25. YOLO used non-maximum suppression to keep the higher-scoring box when two boxes shared more than 70% of their combined area (intersection over union, or IoU, above 0.70). SAM processed each image at an input size of 1,024 pixels and drew one runner mask per retained box. For the 50% run, we kept the original 217 human-labeled images and added more from each platform in the same proportions, giving 543 images with human masks and 543 with SAM masks. For the 75% run, we expanded that same subset to 815 images and used SAM for the remaining 271. We repeated these draws with seeds 42, 43, and 44. The 100% baseline used human masks on every training image.

| Platform | Training crops | Validation crops | Total |
|---|---:|---:|---:|
| Ground (GI) | 368 | 92 | 460 |
| Aerial, 5 m (AI5) | 362 | 91 | 453 |
| Aerial, 10 m (AI10) | 356 | 89 | 445 |
| **Total** | **1,086** | **272** | **1,358** |

Across all four labeling levels and three seeds, YOLO11x-seg used the same pretrained weights and the same 1,086 training images at 320 × 320 pixels. Training ran on a standalone PC with one NVIDIA GeForce RTX 5080 GPU (16 GB). All runs used a batch size of 32 and stochastic gradient descent (SGD) with a base learning rate of 0.01 and Nesterov momentum of 0.9. With a 1,000-epoch limit and early stopping after 20 consecutive epochs without a better validation score, the 12 runs lasted 21–148 epochs. Each run’s best checkpoint had the highest sum of box and mask mAP50–95 on the same 272 validation crops used for final scoring.

## Results and Discussion

The table below shows the key performance metrics for each of the four labeling levels, averaged over three runs.

| SAM-labeled share | Human-labeled share | Mask precision | Mask recall | Mask F1 | Mask mAP50 |
|---|---:|---:|---:|---:|---:|
| 0% (baseline) | 100% | 0.7174 | 0.6902 | 0.7031 | 0.7094 |
| 25% | 75% | 0.6249 | 0.5956 | 0.6089 | 0.5951 |
| 50% | 50% | 0.6630 | 0.5751 | 0.6151 | 0.5895 |
| 80% | 20% | 0.6056 | 0.5237 | 0.5598 | 0.5034 |

These results illustrate a tradeoff between segmentation accuracy and the time researchers could save by labeling fewer images by hand. With SAM labeling 80% of the training images, mean validation scores were 15.6% to 29.0% lower than the fully human-labeled baseline. Validation performance generally declined as SAM labeled a larger share of the training images, with little change in mean mask mAP50 between 25% SAM (0.5951) and 50% SAM (0.5895). The 50% SAM setting had higher mean mask precision, a slightly higher mean F1 score, and lower mean recall. In each repeat, 271 training images received SAM labels in both settings. On those images, the detector proposed fewer runner boxes at 50% SAM labeling. Across the three repeats, the share of SAM masks that matched a human outline rose from 37.6% to 45.3%, while the share of annotated runners with a matching mask fell from 71.3% to 59.1% (mask IoU of at least 0.50). This difference in the training labels may help explain why a larger share of validation predictions matched real runners even as the model missed more of them.

## What the predicted runners look like

![Three validation images, one per platform. Rows show the ground image (GI), the 5 m drone image (AI5), and the 10 m drone image (AI10). Columns show the original image, the human-drawn ground truth, and YOLO11x-seg predictions for 80% SAM (20% human), 50% SAM (50% human), and 25% SAM (75% human) training labels.](docs/figures/runner-validation-by-platform.png)

All three models picked up the runners in these images, but they differed in how much background they labeled as runner. On GI, all three traced the runners on the right, with the 50% SAM model following the human outlines most closely. On AI5, the 80% SAM model gave the closest match, while the 50% SAM model also marked two broad patches near the center. On AI10, the 80% SAM model added several marks away from the runner, and the 50% SAM model added only one.

## Conclusion

SAM reduced the number of training images that needed hand-drawn masks by up to 80%, but the model missed more runners at that level. Hand-labeling half the images gave nearly the same validation mask mAP50 as hand-labeling three quarters. The model trained entirely on human masks performed best overall. Vision foundation models such as SAM show promise for annotating agricultural images. A next step is to compare other models with SAM at the same labeling levels, measuring both annotation time and how accurately YOLO segments runners after training on their masks.
