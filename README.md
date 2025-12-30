# FGSR-HDA

> [FGSR-HDA: Fine-Grained Ship Recognition in SAR Images Assisted by Optical Images Based on Hierarchical Distillation and Alignment]

<!-- [ALGORITHM] -->

## Abstract

Research on SAR image recognition of ship targets has advanced significantly, yet inherent speckle noise and texture scarcity challenge fine-grained identification. Optical and Synthetic Aperture Radar (SAR) images exhibit complementary characteristics in information representation, offering the potential for optical-assisted fine-grained SAR recognition. Nevertheless, existing fine-grained ship datasets for both optical and SAR images are not yet comprehensive, and current cross-modal methods often suffer from performance limitations due to neglecting the inherent differences between modalities and the specific requirements of fine-grained tasks. To address these issues, a mixed optical and SAR dataset for large-ship fine-grained recognition (MOSAR-Ship) is constructed in this paper, comprising 37 fine-grained categories with 3,138 SAR and 1,294 optical patches. A cross-modal fine-grained ship recognition method based on hierarchical distillation and alignment (FGSR-HDA) is further proposed. We design a hybrid backbone network (ResViTNet) that serially connects ResNet34 and Vision Transformer (ViT), where the convolutional module extracts local details like components and textures, while the ViT provides global contextual enhancement to these local features. Building upon this, a targeted knowledge transfer strategy is devised: knowledge distillation based on KL divergence enables the SAR branch to learn local discriminative knowledge from optical images, while contrastive learning aligns global features in the high-level semantic space, thereby constructing modality-invariant embedding representations. Furthermore, a multi-layer perceptron weight masking mechanism is introduced to achieve sample-level guidance. Experiments show the proposed method significantly outperforms single-modal methods and domain adaptation methods on MOSAR-Ship. In few-shot experiments with limited SAR labeled data, the proposed method also exhibits exceptional learning capabilities and robustness, effectively transferring knowledge from the information-rich optical modality to the data-scarce SAR modality. This work provides new insights for cross-modal fine-grained recognition of remote sensing targets.

## MOSAR-Ship Dataset
The MOSAR-Ship dataset constructed in this paper comprises data collected from 13 major ports, including a total of 554 L1-level high-resolution Gaofen-3 SAR images and 103 Level-19 Google Earth optical images. It provides detailed fine-grained annotations of large-scale ship targets, with spatial resolutions of 1 meter and 0.54 meters, respectively.
The dataset comprises 37 fine-grained categories of large ships, with a total of 3,138 SAR ship patches and 1,294 optical ship patches
<div align=center>

![framework](figs/dataset_category.png)

</div>

<div align=center>

![framework](figs/dataset_sample.png)

</div>

The dataset link will be made public soon.

## Overall Structure
The backbone network ResViTNet constructed in this paper is a dual-stream architecture that serially connects ResNet34 and a Vision Transformer (ViT). First, the optical branch of the backbone network is pre-trained using optical images rich in texture and color information, and the weights of this optical branch, having learned knowledge from optical imagery, are subsequently frozen. Then, optical and SAR images are simultaneously input into their respective, parameter-independent backbone networks, with only the weights of the SAR branch being updated. Fine-grained ship recognition assisted by optical images is achieved through hierarchical distillation and alignment. ResViTNet consists of a local feature extractor (ResNet34) and a global feature extractor (ViT).

<div align=center>

![framework](figs/Structure.png)

</div>

## Experiments result
FGSR-HDA is compared with other existing methods through comparative experiments. The methods included for comparison are: ResNet34, which performs best on the SAR modality; the transfer learning approach of optical pre-training followed by SAR fine-tuning; domain adaptation methods including DANN, DSAN [40], and ZSDA [41]; and TransOSS [42], a method utilizing contrastive learning for cross-modal ship re-identification. Among the domain adaptation methods, DANN is a representative contrastive learning method within adversarial learning approaches. It learns domain-invariant representations by adversarial learning that confuses domain features through feature extractors and domain discriminators. The DSAN method is a representative metric discrepancy-based method, which aligns domain distributions by minimizing the Local Maximum Mean Discrepancy (LMMD) between the source and target domains. 

<div align=center>

![framework](figs/result.png)

</div>


## Contact
Welcome to raise issues or email to wangmh0127@qq.com for any question regarding our FGSR-HDA and MOSAR-Ship dataset.

## Citation

```

```