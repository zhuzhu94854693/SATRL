The SATRL framework aims to perform USCD by jointly exploiting visual and semantic information from bitemporal remote sensing images. As illustrated in Figure 1, it consists of four main components: bitemporal feature extraction, semantic representation, semantic-aware temporal discrepancy modeling, and change prediction.

Given a pair of co-registered images, a shared pretrained visual encoder extracts deep features, which are mapped into a common representation space through a projection module. Meanwhile, semantic probability maps are generated using either pretrained semantic priors or learnable semantic prototypes. Based on these representations, SATRL establishes two complementary pathways. The first combines visual feature distance and semantic probability discrepancy to generate a semantic-aware temporal discrepancy score, from which pseudo-change labels are automatically obtained through adaptive thresholding. The second feeds the projected bitemporal features, their absolute difference, semantic probability differences, and visual feature distance into a convolutional change decoder, which is optimized using the pseudo-change labels and a temporal semantic consistency constraint.

During inference, the decoder predicts binary change regions, while the semantic probability maps provide land-cover categories at both observation dates. These outputs are further integrated to generate semantic transition maps, enabling joint binary change localization and semantic transition analysis within a unified framework.

 <img width="1687" height="1058" alt="t" src="https://github.com/user-attachments/assets/ce2a228d-2833-4a98-afda-804603d56d92" />
 
Figure 1. Framework of the SATRL method.
