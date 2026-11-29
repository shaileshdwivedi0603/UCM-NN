# CS5720 Neural Networks and Deep Learning - Home Assignment 5: Short Answer Questions

University of Central Missouri, Fall 2026

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

This assignment is all short-answer questions, so there's no code. All the answers are below.

---

## 1. GPT (Generative Pre-Trained Transformer)

**(a) Purpose and how it generates text**

GPT is a language model whose main purpose is to **generate text**: continuing a prompt, answering questions, writing, summarising and so on. It's built from the **decoder** part of the Transformer, with masked self-attention, so each token can only look at the tokens before it.

It generates text **autoregressively**, one token at a time. Given the prompt, the model outputs a probability for every token in its vocabulary to be the next one. One token is chosen, either the most likely or sampled using temperature or top-k/top-p, and added to the end of the input. The process then repeats with the longer input until it reaches a stop token or a length limit. So the whole text is built by repeatedly predicting "what comes next".

**(b) Pretraining and fine-tuning**

- **Pretraining:** GPT is first trained on a huge amount of unlabeled text (books, websites, etc.) with one simple objective: predict the next token. No human labels are needed, because the next word in the text is the label. Doing this over billions of words teaches the model grammar, facts about the world, and some reasoning ability.
- **Fine-tuning:** The pretrained model is then trained further on a much smaller, task-specific dataset. In the original GPT this meant labeled data for tasks like classification or question answering, usually with a small output layer added on top. For chat models like ChatGPT it means instruction-following examples and human feedback (RLHF). Fine-tuning adapts the general language knowledge from pretraining to a specific job, without having to learn language from scratch again.

Larger GPT models (GPT-3 onwards) can often do new tasks without any fine-tuning, just from instructions or a few examples written in the prompt (zero-shot or few-shot prompting).

## 2. BERT (Bidirectional Encoder Representations from Transformers)

**(a) Purpose and how it differs from GPT**

BERT's main purpose is to **understand text**, not generate it. It produces contextual representations of words and sentences that are then used for tasks like sentiment classification, named entity recognition, question answering (finding the answer span in a passage) and sentence similarity.

Differences from GPT:
- **Architecture:** BERT uses the Transformer **encoder** stack, while GPT uses the **decoder** stack.
- **Direction:** BERT is **bidirectional**. Every word can attend to the words on both its left and its right, so its representation uses the full context. GPT is **unidirectional** (left to right), because each token can only see earlier tokens.
- **Use:** that makes BERT good at understanding and classification tasks but not designed for generating text. GPT is naturally suited to generation.

**(b) Two pretraining tasks**

1. **Masked Language Modeling (MLM):** About 15% of the tokens in each sentence are hidden (most are replaced with a `[MASK]` token), and the model has to predict the original words from the surrounding context on both sides. For example: "The [MASK] barked at the mailman" → "dog". *Purpose:* this is what makes bidirectional training possible. Plain next-word prediction can't be bidirectional, because the model would be able to see the answer. MLM forces BERT to use both left and right context to understand each word.
2. **Next Sentence Prediction (NSP):** The model is given two sentences, A and B. Half the time B really follows A in the original text, and half the time it's a random sentence. The model has to predict which case it is. *Purpose:* it teaches BERT about the relationship between sentences, which matters for tasks like question answering and natural language inference, where the model has to reason across two pieces of text.

## 3. Vision Transformer (ViT)

**(a) What ViT is and how it classifies images**

The Vision Transformer applies the standard Transformer encoder, originally designed for text, to images, with no convolutional layers. It works like this:
1. The image is cut into fixed-size **patches**, for example 16 × 16 pixels. A 224 × 224 image becomes 196 patches.
2. Each patch is flattened and passed through a linear layer to make a **patch embedding**. These play the role of "words".
3. A special learnable **[CLS] token** is added at the start, and **positional embeddings** are added so the model knows where each patch came from in the image.
4. The sequence goes through Transformer encoder layers, where **self-attention** lets every patch look at every other patch, so the model can relate distant parts of the image.
5. The final output for the **[CLS] token** goes to a small classification head (an MLP) that predicts the class.

**(b) Adapting a pretrained ViT to a new task**

This is transfer learning. Take a ViT pretrained on a large dataset (for example ImageNet-21k), **remove its original classification head** and **replace it with a new linear layer** that has one output per class in the new task. Then either:
- **freeze** the Transformer encoder and train only the new head (fast, and good for small datasets), or
- **fine-tune** the whole model, or just its last few layers, with a small learning rate (usually more accurate when there's enough data).

New images have to be preprocessed the same way as in pretraining (same size and normalisation). If the new images have a different resolution, the positional embeddings are interpolated to fit the new number of patches. ViTs need a lot of data to learn well from scratch, so starting from pretrained weights is the normal way to use them.

## 4. Transfer Learning Fundamentals

**(a) Definition and why it helps with limited labeled data**

Transfer learning means taking a model trained on one task or dataset (the **source**), usually a large one, and reusing what it learned for a different but related task (the **target**). In practice, you take a pretrained network, keep its learned layers as a starting point, replace the output layer, and train on the new data.

It's useful when labeled data is limited because a deep network trained from scratch on a small dataset has far more parameters than examples, so it overfits. A pretrained model has already learned general features: edges, textures and shapes for images, or grammar and word meaning for text. Only the task-specific part has to be learned from the small dataset, so you get much better accuracy from fewer labels, faster training, and less computing power. I saw this in Home Assignment 3, where a pretrained MobileNetV2 reached about 90% accuracy on a few thousand flower photos in a few minutes.

**(b) Two key challenges**

1. **Domain mismatch (domain shift):** If the source and target data are very different, for example a model pretrained on everyday photos being used on X-rays or satellite images, the learned features may not transfer well. In bad cases transfer can even hurt performance compared with training from scratch. This is called **negative transfer**.
2. **Overfitting and catastrophic forgetting when fine-tuning:** With a small target dataset, fine-tuning too many layers or using too high a learning rate can overfit the new data and **destroy the useful pretrained knowledge**. Deciding how many layers to freeze, and which learning rate to use, takes careful tuning.

(Other challenges include pretrained models carrying over the **biases** in their source data, and large pretrained models being expensive to fine-tune and deploy.)

## 5. Self-Supervised Learning and Autoencoders

**(a) Self-supervised vs supervised learning**

In **supervised learning**, every training example needs a label provided by a human, like "cat" or "positive review". Collecting those labels is slow and expensive. In **self-supervised learning**, the labels are **created automatically from the data itself**, by hiding or changing part of the input and training the model to predict it. Examples: predicting the next word (GPT), predicting masked words (BERT), reconstructing the input (autoencoders), or recognising that two augmented crops come from the same image (contrastive learning). No human labeling is needed, so huge unlabeled datasets can be used. The model learns general representations, which are then fine-tuned on a small labeled dataset for the real task.

**(b) Encoder and decoder in an autoencoder**

An autoencoder is trained to output a copy of its own input, through a narrow **bottleneck** in the middle.
- The **encoder** compresses the input into a much smaller **latent representation** (code). Because the bottleneck is small, it can't just copy everything. It has to learn the most important features and patterns in the data.
- The **decoder** takes that compressed code and tries to **reconstruct** the original input from it.

The two are trained together to minimise the **reconstruction error** between the input and the output. After training, the encoder is useful by itself for dimensionality reduction or feature extraction, and the full autoencoder can be used for denoising (with denoising autoencoders) or anomaly detection, where inputs that reconstruct badly are unusual.

## 6. Generative Adversarial Networks (GANs)

**(a) The two components**

1. **Generator:** takes random noise (a random vector) as input and turns it into a fake sample, such as an image. Its goal is to produce samples that look like they came from the real training data.
2. **Discriminator:** a classifier that receives either a real image from the training set or a fake one from the generator, and predicts whether it's **real or fake**.

**(b) How adversarial training makes images more realistic**

The two networks are trained against each other in a game:
- The **discriminator** is trained to get better at telling real images from fakes.
- The **generator** is trained to **fool the discriminator**. Its loss is low when the discriminator labels its fakes as real.

The generator never sees the real images directly. It learns through the gradients that flow back from the discriminator, which effectively tell it *what made the fake look fake*. Each time the discriminator finds a new flaw, like blurry edges or the wrong textures, the generator is pushed to fix it. As the discriminator gets stronger, the generator has to produce more and more realistic images to keep fooling it. Ideally the competition reaches a point where the fakes can't be told apart from real data and the discriminator can only guess (50/50). In practice GAN training can be unstable. Common problems are **mode collapse**, where the generator only produces a few kinds of outputs, and one network overpowering the other.

## 7. Few-Shot and Zero-Shot Learning

**(a) The difference**

- **Few-shot learning:** the model must recognise a new class from only a **few labeled examples** of it, for example 1-5 images per class ("5-way 1-shot" means 5 new classes with 1 example each). It usually relies on prior knowledge from training on other classes, using methods like metric learning (prototypical/Siamese networks) or meta-learning.
- **Zero-shot learning:** the model must recognise a class it has **never seen a single example of**. Instead, it uses some other description of the class, such as text, attributes or word embeddings, to connect the new class to what it already knows.

So few-shot means "a handful of examples", and zero-shot means "no examples at all, only a description".

**(b) How CLIP does zero-shot image classification**

CLIP (Contrastive Language-Image Pre-training) has two encoders: an **image encoder** (a ViT or ResNet) and a **text encoder** (a Transformer). It was trained on about 400 million image-caption pairs from the internet using **contrastive learning**: in a batch, the embedding of each image is pulled close to the embedding of its own caption and pushed away from all the other captions. Both encoders end up mapping into the **same shared embedding space**, where matching images and texts are close together.

To classify an image **zero-shot**:
1. Write each class name as a text prompt, for example "a photo of a dog", "a photo of a cat", "a photo of a car".
2. Encode all the prompts with the text encoder, and the image with the image encoder.
3. Compute the **cosine similarity** between the image embedding and each text embedding.
4. Apply softmax to the similarities. The class whose text is most similar to the image is the prediction.

No training on the new classes is needed. To add a class, you just write another text prompt, which is what makes it zero-shot.

## 8. Bias and Discrimination in AI

**(a) An example of AI discrimination from Chapter 12**

**Criminal sentencing (COMPAS):** COMPAS is a risk-assessment algorithm used in US courts to predict how likely a defendant is to commit another crime. Judges can use the score in bail and sentencing decisions. ProPublica's investigation, shown in the lecture, compared two people arrested for petty theft:
- **Vernon Prater**, a white man with a serious record (2 armed robberies and 1 attempted armed robbery), was rated **low risk (3)**. He later committed a grand theft.
- **Brisha Borden**, a Black woman whose record was 4 juvenile misdemeanours, was rated **high risk (8)** after she and a friend took a kid's bike and scooter that were sitting outside. She **did not re-offend**.

This wasn't a one-off. Across thousands of cases, ProPublica found that Black defendants who didn't re-offend were almost twice as likely as white defendants to be wrongly labeled high risk, while white defendants were more often wrongly labeled low risk. When a tool like this influences how long someone spends in jail, those errors cause real harm.

Chapter 12 has another clear example: **Amazon's recruiting algorithm**, which learned to systematically downgrade women's CVs for technical jobs like software developer. It had been trained on the company's past hiring, which was mostly men, so it penalised résumés that mentioned things like "women's chess club", and Amazon scrapped it in 2018.

**(b) How biased training data leads to unfair predictions**

A model learns whatever patterns are in its training data, including unfair ones, and it has no way of knowing which patterns are unfair. It treats them as facts to repeat. The lecture's **image-tagging example** (Zhao et al., 2017) shows this directly. In the training images, people cooking in kitchens were mostly women, so the model learned "kitchen → woman" and started labeling **men in kitchens as women**. The model didn't just copy the bias; it **amplified** it, making the association stronger than it was in the data. The same thing happens in **language translation**: Turkish has a gender-neutral pronoun ("o"), but the translation model turned "o bir doktor" into "**he** is a doctor" and "o bir hemşire" into "**she** is a nurse", because that's how the words most often appeared together in its training text.

Some of the ways this happens:
- **Historical bias:** if the data records past human decisions that were biased, like who got hired or arrested, the model learns to repeat them, as in the Amazon and COMPAS cases.
- **Under-representation:** if a group has few examples, the model works worse for them. In the lecture's examples, face recognition mixed up Asian employees while getting everyone else right, and a Nikon camera kept asking "Did someone blink?" when photographing Asian faces.
- **Proxy features:** even if race or gender are removed, other features like zip code, name or school can stand in for them, so the model still discriminates indirectly.

Because these models make decisions at a huge scale, and people tend to trust a computer's output as objective, the unfair patterns get repeated across thousands of people and can be harder to notice and challenge than a single biased person.

## 9. Fairness, Accountability, and Transparency (FAT)

**(a) Definitions**

- **Fairness:** the algorithm should **treat people fairly**. Its decisions shouldn't systematically disadvantage people because of protected attributes like race, gender, age or religion. The lecture gives two ways to define this mathematically:
  - **Group fairness:** the proportion of a protected group that gets a positive outcome, such as being approved or hired, should match the proportion in the population as a whole.
  - **Individual fairness:** similar individuals should be treated similarly.
- **Accountability:** setting up the same kind of **oversight for algorithmic decision-makers that already exists for human decision-makers**, like policymakers and courts. That means deciding **who is responsible** when a model behaves badly:
  - the **developers**, who should design the system to follow pre-defined rules that can be checked ("procedural regularity")
  - the **data providers**
  - the **regulators**, who set the scope of oversight, for example requiring companies to describe and explain model failures

  "The algorithm decided" shouldn't be accepted as an excuse.
- **Transparency:** **clearly communicating an algorithm's capabilities and limitations**. Deep learning models are often opaque and hard for people to understand, so users can't answer questions like "Why did you do that?", "When do you fail?", "When can I trust you?" or "How do I correct an error?" Transparency means being open about how the model works, what data it was trained on and where it fails, and using explainable AI techniques so its decisions can be understood and questioned. The lecture also points out a tradeoff: deep learning gives the highest accuracy but the lowest explainability, compared with models like decision trees.

**(b) Two approaches to reducing bias**

The lecture describes fairness methods at three stages of the pipeline. Here are two of them:

1. **Pre-processing (modifying the training data):** fix the data before the model ever sees it. For example, **reweighing** gives different weights to training examples, so under-represented groups count as much as everyone else and historical imbalances are corrected. Other options are collecting more data for groups that are missing or under-represented, or editing feature values and labels to remove patterns linked to protected attributes. In the "men in kitchens" example, balancing the number of men and women in cooking images would stop the model from learning "kitchen → woman".
2. **Optimization at training time (changing the algorithm or features):** change how the model learns. One way is to **add a regularization term to the objective function that penalises unfairness**, for example a penalty that grows when the model's positive rate or error rate differs between groups. The model then has to balance accuracy against fairness (IBM's toolkit calls this the "Prejudice Remover"). **Adversarial debiasing** works similarly: a second network tries to guess the protected attribute from the model's predictions, and the main model is trained so that it can't. Another option is to **remove features that reflect bias**, like gender or race, though proxy features may also need to be handled.

The third stage is **post-processing the predictions**. A useful check here is the **counterfactual test**: change a single feature, such as gender, keep everything else the same, and see whether the prediction changes. If it does, the model is using that attribute unfairly, and its outputs can be adjusted, for example with group-specific thresholds (equalized odds post-processing). Toolkits like **IBM's AI Fairness 360** provide 70+ fairness metrics and 10+ bias-mitigation algorithms covering all three stages.
