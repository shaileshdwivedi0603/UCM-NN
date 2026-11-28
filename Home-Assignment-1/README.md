# CS5720 Neural Networks and Deep Learning - Home Assignment 1

University of Central Missouri, Fall 2026

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

## Files

- `q1_tensor_manipulations.py` - Q1, tensor reshaping, transpose and broadcasting
- `q2_loss_functions.py` - Q2, MSE vs categorical cross-entropy with a bar chart
- `q3_optimizers.py` - Q3, MNIST trained with Adam and with SGD
- `q4_tensorboard.py` - Q4, MNIST with TensorBoard logging
- `outputs/` - charts from Q2 and Q3
- `logs/fit/` - TensorBoard logs from Q4

## How to run

I used Python 3.12 and TensorFlow 2.21 on Windows.

```
cd Home-Assignment-1
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python q1_tensor_manipulations.py
python q2_loss_functions.py
python q3_optimizers.py
python q4_tensorboard.py
tensorboard --logdir logs/fit
```

Then open http://localhost:6006 to see TensorBoard.

Note: with TensorFlow 2.21, TensorBoard didn't get installed along with TensorFlow, so I had to add it to requirements.txt separately.

---

## Q1. Tensor Manipulations & Reshaping

I created a random (4, 6) tensor with `tf.random.uniform` and used `tf.rank` and `tf.shape` to get its rank and shape. Then I reshaped it to (2, 3, 4) with `tf.reshape` and transposed it to (3, 2, 4) with `tf.transpose(perm=[1, 0, 2])`, which swaps the first two axes. Finally I added a (1, 4) tensor `[[1, 2, 3, 4]]` to it to show broadcasting.

Output:

```
original:           rank = 2, shape = [4 6]
reshaped:           rank = 3, shape = [2 3 4]
transposed:         rank = 3, shape = [3 2 4]
small:              rank = 2, shape = [1 4]
transposed + small: rank = 3, shape = [3 2 4]
```

**How broadcasting works:** When two tensors of different shapes are added, TensorFlow compares their shapes starting from the last dimension. The dimensions have to be equal, or one of them has to be 1. If one tensor has fewer dimensions, TensorFlow treats it as having extra 1s at the front. So (1, 4) becomes (1, 1, 4), and it gets stretched to (3, 2, 4) to match the other tensor. In practice this means the row [1, 2, 3, 4] is added to every row of the bigger tensor. TensorFlow doesn't actually copy the data to do this. If the shapes can't be matched (for example 4 and 3), it throws an error.

## Q2. Loss Functions

I used one-hot labels for 3 samples and 3 classes, and three sets of predictions: the original ones, a slightly better set (more confident in the right class) and a slightly worse set. For each set I calculated MSE and categorical cross-entropy using the Keras loss functions.

| Predictions | MSE | CCE |
|---|---|---|
| Original | 0.0378 | 0.3122 |
| Slightly better | 0.0094 | 0.1435 |
| Slightly worse | 0.1111 | 0.6324 |

![Loss comparison](outputs/q2_loss_comparison.png)

Both losses go down when the predictions get better and up when they get worse, but CCE changes by a lot more. That's because CCE takes -log of the probability given to the correct class, so it punishes low confidence much more heavily. MSE on probabilities can never go above 1. This is also why cross-entropy is normally used for classification and MSE for regression.

## Q3. Adam vs SGD

I trained the same network twice on MNIST (Flatten, Dense 128 with ReLU, Dropout 0.2, Dense 10 with softmax) for 5 epochs. The first run used Adam and the second used plain SGD, with default learning rates for both. The test set was used for validation.

| Optimizer | Train acc (epoch 5) | Val acc (epoch 5) |
|---|---|---|
| Adam | 0.9762 | 0.9756 |
| SGD | 0.9254 | 0.9408 |

![Adam vs SGD](outputs/q3_adam_vs_sgd.png)

Adam learns much faster. It already had 95.6% validation accuracy after the first epoch, which SGD still hadn't reached after 5 epochs. SGD is still improving at the end, so it would probably catch up with more epochs, a higher learning rate or momentum. Validation accuracy is slightly higher than training accuracy for both models, mainly because dropout is only active during training.

## Q4. TensorBoard

I trained the same model with Adam for 5 epochs and added the `TensorBoard` callback, which saves logs to `logs/fit/<timestamp>`. To view them, run `tensorboard --logdir logs/fit` and open the Scalars tab.

| Epoch | Train acc | Val acc | Train loss | Val loss |
|---|---|---|---|---|
| 1 | 0.9132 | 0.9564 | 0.2961 | 0.1420 |
| 2 | 0.9581 | 0.9707 | 0.1422 | 0.0996 |
| 3 | 0.9680 | 0.9748 | 0.1072 | 0.0837 |
| 4 | 0.9733 | 0.9750 | 0.0879 | 0.0827 |
| 5 | 0.9767 | 0.9767 | 0.0754 | 0.0771 |

### Questions

**1. What patterns do you observe in the training and validation accuracy curves?**

Both curves go up quickly in the first couple of epochs and then start to flatten out. Validation accuracy starts higher than training accuracy (95.6% vs 91.3% in epoch 1). There are two reasons for this: dropout is turned off during validation, and the training accuracy for an epoch is an average over the whole epoch, including the early batches when the model was still bad. The gap closes each epoch, and by epoch 5 both are at about 97.7%. The loss curves look the same but going down. Since validation loss is still dropping, the model isn't overfitting yet.

**2. How can you use TensorBoard to detect overfitting?**

Look at the training and validation curves together in the Scalars tab. If training loss keeps going down but validation loss stops improving or starts going up, the model is overfitting. You'll also see the gap between training and validation accuracy getting wider. The best point to stop training is where validation loss is lowest. TensorBoard also lets you compare several runs, for example with different dropout values. To fix overfitting you could use early stopping, more dropout or regularization, or a smaller model.

**3. What happens when you increase the number of epochs?**

At first both accuracies keep improving, but by smaller amounts each epoch. After a while validation accuracy stops improving (probably around 98% for this model), while training accuracy keeps going up towards 100%. At that point the model is just memorizing the training data, so validation loss starts going up and it's overfitting. More epochs only help up to a point, which is why early stopping on validation loss is useful.
