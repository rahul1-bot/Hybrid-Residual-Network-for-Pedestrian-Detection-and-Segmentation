# _An Efficient Hybrid Residual Network for Pedestrian Detection and Segmentation_

## _Authors_
* Rahul Sawhney<sup>1</sup>
* Aabha Malik<sup>1</sup>
* Rishita Khurana<sup>1</sup>

## _Abstract_
Pedestrian detection is a vital and important issue which needs to be addressed as it has many applications in different fields such as advanced mechanics, automotive safety, and most importantly surveillance. A large part of the advancement of the previous few years has been driven by the accessibility of testing public datasets and proposing fruitful solutions to the problem. Object detection for the most part requires sliding-window classifiers in custom or anchor-based expectations in present day profound learning draws near. To proceed with the quick pace of advancement, another point of view where identifying objects is inspired as an undeniable level semantic object detection task is presented in this paper and further developed assessment measurements, showing that generally utilized per-window measures are less effective and can neglect to anticipate execution on full pictures are also presented. The proposed hybrid model has the baseline of MobileNet, with the integration of skip connection of ResNet50 with Faster RCNN and focuses all over the picture and extract all the important features that are required for detection. Nonetheless, in contrast to these customary low-level provisions, the proposed model goes for a more elevated level detection. Subsequently, in this paper, pedestrian detection is streamlined as a straight-forward focus and scale expectation task through convolutions. Thusly, the proposed technique is basically basic, it presents competitive precision and great speed and prompts a new attractive pedestrian detector.

## _Dataset_
https://www.cis.upenn.edu/~jshi/ped_html/

## _How to run_
Download and unzip the dataset above, then pass its folder:

```bash
pip install torch torchvision scikit-learn pandas matplotlib pillow
python pedestrian_code.py path/to/PennFudanPed
```

The first run also downloads the pretrained Faster R-CNN weights.
