# Stroke-sequence classifier

Each drawing produces one sequence of length *T*. At each point, the input contains the horizontal and vertical displacement from the previous point, each divided by 255, and a binary indicator that the current stroke ends at that point. The first displacement starts at the origin. A pen lift contributes a boundary flag and preserves the displacement to the next stroke. We construct each training view before encoding it, zero-pad the batch, and pack sequences using their individual lengths. Consequently, a duplicated endpoint contributes a recurrent step, even when its displacement is zero. Padding contributes none.

![Packed sequence, two forward LSTM layers, and ten-class prediction head](../figures/lstm_architecture.svg)

*Figure 1. All four sequence conditions share the same classifier. T is the number of points after that condition's preprocessing. The readout uses the top layer's hidden state at point T for each drawing.*

The classifier has two unidirectional LSTM layers with 128 hidden units each. The first reads the three input features. The second reads the first layer's output after dropout. Both layers begin with zero hidden and cell states for each drawing and carry those states across stroke boundaries. The second layer's final valid hidden state passes through dropout and a linear projection to ten logits. Training minimizes mean multiclass cross-entropy on those logits by backpropagating through the full drawing. At inference, softmax gives class probabilities and the largest logit identifies the predicted category.

The first layer has 68,096 trainable parameters, the second has 132,096, and the head has 1,290, for a total of **201,482**. Each recurrent layer includes input and recurrent weights and two bias vectors for its four gates.


## Training and model selection

Within a run seed, the four LSTM conditions start from the same parameters and see the same permutation of original drawings each epoch. A separate random generator controls minibatch order. The duplication and boundary conditions also share the per-drawing mask and mixture decision for that epoch. Clean validation uses original drawings, with canonicalization applied for the canonical condition. Evaluation disables dropout.

AdamW uses beta_1 = 0.9, beta_2 = 0.999, epsilon = 10^-8, weight decay 10^-4 on weights, batches of 128, and a global gradient-norm limit of 1. The main-run trains each condition with seeds 16, 18, and 20 for up to 50 epochs. Eight consecutive epochs without a lower clean validation loss trigger early stopping. A strictly lower loss replaces the checkpoint, so an exact tie preserves the earlier epoch.


## Ordinary-LSTM pilot

We used seed 16 to compare four learning-rate and dropout combinations. We selected 256 training drawings and 100 validation drawings per category from their respective manifests using a fixed hash rank. Every candidate saw the same 2,560 training and 1,000 validation originals for ten epochs, or 200 optimizer updates each. The epoch cap and subset sizes were pilot design choices. The selection criterion was the lowest clean validation cross-entropy achieved by any checkpoint.

| Learning rate | Dropout at both sites | Best epoch | Validation cross-entropy | Accuracy at that epoch |
|--------------:|----------------------:|-----------:|-------------------------:|-----------------------:|
|        0.0003 |                  0.10 |         10 |                   2.0318 |                  25.9% |
|        0.0003 |                  0.20 |         10 |                   2.0083 |                  26.3% |
|        0.0010 |                  0.10 |         10 |                   1.9264 |                  33.2% |
|    **0.0010** |              **0.20** |     **10** |               **1.8940** |              **33.3%** |

![Training and clean validation cross-entropy and accuracy over ten epochs for all four settings](../figures/lstm_pilot_curves.png)

*Figure 2. Dashed lines show training metrics accumulated during optimization with dropout active. Solid lines show clean validation metrics evaluated at the end of each epoch. Dots mark the checkpoint selected by validation loss within each run.*

At both dropout rates, learning rate 0.001 gave lower validation loss than 0.0003. At 0.001, changing dropout from 0.10 to 0.20 lowered loss by 0.0324 while changing accuracy by one drawing out of 1,000. We froze learning rate **0.001** and dropout **0.20** for the LSTM comparisons. All four reached their lowest observed validation loss at the ten-epoch cap. These single-seed measurements establish the pilot choice. The full comparison runs below measure variation across seeds.


## Main runs

Each of the four LSTM conditions was trained on all 40,000 training originals with seeds 16, 18, and 20, using the frozen learning rate and dropout. The runs used Python 3.14.4, PyTorch 2.15.0, and an NVIDIA GeForce RTX 5090; the pilot above used PyTorch 2.5.1 on a CPU. All twelve runs stopped early, before the 50-epoch cap.

| Condition   | Best epoch (seeds 16, 18, 20) | Validation cross-entropy | Validation accuracy |
|-------------|------------------------------:|-------------------------:|--------------------:|
| Ordinary    |                    29, 32, 29 |          0.312 &plusmn; 0.007 |      90.36 &plusmn; 0.29% |
| Duplication |                    38, 40, 27 |          0.284 &plusmn; 0.011 |      91.25 &plusmn; 0.45% |
| Boundary    |                    36, 34, 39 |          0.280 &plusmn; 0.007 |      91.43 &plusmn; 0.16% |
| Canonical   |                    30, 25, 28 |          0.312 &plusmn; 0.002 |      90.19 &plusmn; 0.29% |

*Table: Checkpoint with the lowest clean validation loss in each run; mean &plusmn; sample standard deviation across seeds. Canonical validation inputs are canonicalized. Because validation selected the checkpoints, these are not test results; see the [test results](../results/eval_test.md).*

![Training and clean validation cross-entropy and accuracy for the three ordinary-LSTM main runs](../figures/main_ordinary_curves.png)

*Figure 3. Ordinary LSTM, seeds 16, 18, and 20. Lines and dots as in Figure 2. Curves for the other conditions: [duplication](../figures/main_duplication_curves.png), [boundary](../figures/main_boundary_curves.png), [canonical](../figures/main_canonical_curves.png).*
