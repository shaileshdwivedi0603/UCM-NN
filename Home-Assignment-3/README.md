# CS5720 Neural Networks and Deep Learning - Home Assignment 3

University of Central Missouri, Fall 2026

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

## Files

- `README.md` - this file, with the Part I answers and an explanation of Part II
- `part2_q1_convolution_from_scratch.py` - Part II Q1, 2-D convolution written with NumPy loops
- `part2_q2_transfer_learning.py` - Part II Q2, MobileNetV2 transfer learning, frozen vs fine-tuned
- `outputs/` - training loss plot and results table from Q2

## How to run

I used Python 3.12 and TensorFlow 2.21 on Windows.

```
cd Home-Assignment-3
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python part2_q1_convolution_from_scratch.py
python part2_q2_transfer_learning.py
```

Q1 runs instantly. Q2 downloads the flowers dataset (about 220 MB) and the MobileNetV2 weights the first time, then trains two models. That took about 8 minutes on my laptop CPU.

---

# Part I - Short-Answer Questions

## Question 1 - Convolution, Padding, and Stride

**a.** N = 32 (input height/width), F = 5 (filter size), S = 1 (stride), P = 0 (padding).

**b.** N_out = (N − F + 2P) / S + 1 = (32 − 5 + 0) / 1 + 1 = **28**, so the output feature map is **28 × 28**.

**c.** Each of the 16 filters produces one 28 × 28 feature map, so the output volume is **28 × 28 × 16**. The 3 input channels don't appear in the output, because each 5 × 5 filter is really 5 × 5 × 3 and it adds up across all three channels.

**d.** To keep the output at 32 × 32 we need (32 − 5 + 2P) / 1 + 1 = 32, so 2P = 4 and **P = 2**. In general, for stride 1, P = (F − 1) / 2.

## Question 2 - CNN Architectures

**a. AlexNet:** It was the first deep CNN to win the ImageNet competition (2012), and it beat traditional computer vision methods by a large margin. It made deep learning mainstream in computer vision. It also popularised several techniques that are now standard: ReLU activations instead of sigmoid/tanh (much faster training), dropout to fight overfitting, data augmentation, and training on GPUs.

**b. VGGNet's 3 × 3 filters:** Stacking small filters gives the same receptive field as one large filter, but more cheaply and with more non-linearity. Two 3 × 3 layers see a 5 × 5 area, and three see a 7 × 7 area. For C channels, three 3 × 3 layers have 3 × (3·3·C²) = 27C² weights, compared with 49C² for one 7 × 7 layer. There's also a ReLU after each small layer, so the network can learn more complex features. Using the same filter size everywhere also makes the design simple and easy to make deeper.

**c. Inception module:** Instead of picking one filter size, it runs several in parallel on the same input (1 × 1, 3 × 3, 5 × 5 convolutions and 3 × 3 max pooling) and joins their outputs together. This lets the network capture features at different scales in the same layer. To keep the cost down, 1 × 1 convolutions are used before the bigger filters to reduce the number of channels (a "bottleneck"). That's how GoogLeNet managed to be deeper than VGG while using far fewer parameters.

**d. ResNet:** It addresses the **degradation problem** in very deep networks: past a certain depth, adding layers made both training and test accuracy worse. This was not overfitting; it was because very deep plain networks are hard to optimise, partly due to vanishing gradients. A residual block learns F(x) and outputs F(x) + x through a skip connection. If a layer isn't useful, it's easy for it to learn F(x) ≈ 0 and just pass x through. The skip connections also give gradients a direct path backwards, so networks with 100+ layers can be trained.

## Question 3 - Representation Learning and Transfer Learning

**a. Representation learning:** The model learns useful features from the raw data by itself, instead of a person designing them by hand. In older computer vision, people hand-crafted features like edges or SIFT descriptors. A CNN learns its own filters during training, building up layers of representations that make the final task (like classification) easier.

**b. Lower vs higher layers:** Each layer builds on the output of the one before it, and its receptive field grows with depth. Lower layers only see small patches of pixels, so they learn simple, general features like edges, colours and textures. These look similar in almost any CNN trained on any images. Higher layers combine those into larger and more complex patterns, like shapes, object parts (eyes, wheels, petals) and finally whole objects. These are much more specific to the dataset and task the network was trained on.

**c. Transfer learning / fine-tuning:** Transfer learning means taking a model already trained on a large dataset (for example ImageNet) and reusing what it learned for a different, usually smaller, task. Typically the original output layer is replaced with a new one for the new classes. Fine-tuning is one way to do this: instead of keeping all the pretrained weights fixed, some of the layers (usually the higher ones) keep training on the new data with a small learning rate, so they adapt to the new task.

**d. Why start from a pretrained CNN with a small dataset:** A deep CNN has millions of parameters. Trained from scratch on a small dataset, it would overfit (memorise the training images) and generalise poorly. A pretrained network has already learned good general features (edges, textures, shapes) from millions of images, so only the task-specific part needs to be learned from the small dataset. This gives much better accuracy, and it also trains much faster and needs far less computing power.

**e. Freezing vs fine-tuning a layer:** A **frozen** layer's weights are fixed. They aren't updated during training, so the layer acts as a fixed feature extractor and no gradients need to be computed for its weights. A **fine-tuned** layer is unfrozen, so its pretrained weights are used as the starting point and keep being updated by backpropagation on the new data. That lets the layer adapt to the new task, at the cost of more computation and a higher risk of overfitting. Fine-tuning usually uses a small learning rate so the pretrained weights aren't destroyed.

---

# Part II - Programming Questions

## Question 1 - Convolution from Scratch

`part2_q1_convolution_from_scratch.py` stores the input and filter as NumPy arrays (a). It slides the filter over the input with two nested loops (b), and at each position takes the 3 × 3 patch, multiplies it element by element with the filter and sums the result (c). No built-in convolution function is used. The output size comes from N_out = (N − F + 2P) / S + 1.

**Output feature map (d) and shape (e), with stride 1 and padding 0:**

```
[[4 3 4]
 [2 4 3]
 [2 3 4]]
Output shape: (3, 3)
```

For example, the top-left value comes from the patch `[[1,1,1],[0,1,1],[0,0,1]]`. Multiplied by the filter, that leaves 1 + 1 + 1 + 0 + 1 = **4**, from the four corners and the centre.

**f. Changing the stride from 1 to 2:** With stride 2 the filter jumps two positions at a time, so it only visits rows and columns 0 and 2. The output shrinks from 3 × 3 to **2 × 2**, because (5 − 3) / 2 + 1 = 2. The script prints it as well:

```
[[4 4]
 [2 4]]
```

This is just every other row and column of the stride-1 output. A bigger stride means less computation and a smaller feature map (downsampling), but some spatial detail is lost because positions in between are skipped.

## Question 2 - Transfer Learning: Freeze vs. Fine-Tune

**Setup**

- **Pretrained model:** MobileNetV2 with ImageNet weights. The assignment allows "another standard pretrained CNN", and I picked MobileNetV2 because it's much lighter than ResNet50 or VGG16, so both experiments could train on a laptop CPU.
- **Dataset:** TensorFlow's flowers dataset, with 3,670 photos in **5 classes** (daisy, dandelion, roses, sunflowers, tulips). I used 2,936 images for training and 734 for validation (an 80/20 split). Images are resized to 160 × 160.
- **New classifier:** the original 1000-class ImageNet head is removed and replaced with GlobalAveragePooling → Dropout(0.2) → Dense(5, softmax).
- **Same settings for both experiments:** 5 epochs, Adam with learning rate 1e-4, batch size 32. Each experiment starts from a fresh copy of the pretrained network.

**Experiment A - Feature extraction:** The whole MobileNetV2 base is frozen (`base.trainable = False`), so only the new Dense layer is trained.

**Experiment B - Fine-tuning:** The last convolutional block (`block_16` and the final `Conv_1` layer) is unfrozen, and the rest of the network stays frozen. The unfrozen layers are trained together with the new classifier. In both experiments the BatchNorm layers stay in inference mode (`training=False`), so the small batches don't overwrite their ImageNet statistics.

**f. Comparison table** (a. trainable parameters, b. 5 epochs each, c. training time, d. validation accuracy)

| Method | Trainable Parameters | Training Time | Accuracy |
|---|---|---|---|
| Frozen Feature Extractor | 6,405 | 214.7 s | 79.84% |
| Fine-Tuned Network | 892,485 | 261.9 s | 90.60% |

The full network has 2,264,389 parameters. The frozen model trains only 0.3% of them, and the fine-tuned one about 39%.

**e. Training loss**

![Training loss](outputs/q2_training_loss.png)

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Frozen - training loss | 1.7191 | 1.2040 | 0.9372 | 0.7857 | 0.6773 |
| Fine-tuned - training loss | 0.6605 | 0.2613 | 0.1717 | 0.1148 | 0.0768 |
| Frozen - validation accuracy | 47.82% | 67.71% | 73.71% | 76.70% | 79.84% |
| Fine-tuned - validation accuracy | 81.61% | 87.19% | 89.37% | 89.24% | 90.60% |

**g. Discussion**

Fine-tuning gave clearly better results: 90.6% validation accuracy compared with 79.8% for the frozen feature extractor, and its training loss fell much faster (0.08 vs 0.68 after 5 epochs). With frozen layers, only one Dense layer of 6,405 weights can learn, and it has to classify flowers using features that were learned for ImageNet's 1000 classes. Fine-tuning lets the last block, which holds the most task-specific high-level features, adapt to flower details like petal shapes and colours, giving the model 140 times more trainable parameters to fit the new data. That's also why it took longer (262 s vs 215 s, about 22% more): gradients have to be calculated and weights updated for 892,485 parameters instead of 6,405. The difference is smaller than the parameter counts suggest, because both models still run every image forward through the entire network, and that forward pass is most of the work, while backpropagation only goes back through the last block. Laptop timings are also a bit noisy; the frozen run's epochs sped up from 53 s to 28 s as the image files got cached. The downside of fine-tuning is overfitting risk, since its training accuracy reached 98.4% while validation was 90.6%. Freezing is safer and cheaper for very small datasets, while fine-tuning usually wins when there's enough data and the learning rate is kept small.
