# Applied ML System Design — Harmful Content Detection

## ❓ Problem Statement

**Q: design a system for detecting harmful contents on FB**

Note, the question may be vague and needs refinement. Don't directly jump into "hey, i need to build a classifier". that's junior level.

Take some time to frame the problem thoroughly; best it can be done in a 3 phase framework:
1) clarify the problem  
2) establish a business objective  
3) decide on an ML objective  

---

## Step 1 — Problem Framing

### 1.1 Clarify the Problem

scope: we focus on text & images (no video analysis required)

definition: we have to detect "all" harmful contents:
- violence
- pornographic
- ...

action policy:
We only want to take automated actions when the confidence of the model exceeds some baseline human performance.  
e.g., violating content is removed at 95% confidence

We have 50K labelled examples

**Assumptions**
- 1B posts daily
- < 1% harmful

---

### 1.2 Business Objectives

- we want to remove as much harmful contents as possible, subject to being 95% precise.

- also, it's important to take note that not all contents are equal.  
  a pornographic post with single digit views is almost not worth the effort. however, if the post gets millions of views then it's problematic.  
  👉 Key insight: viewership matters

hence, especially we want to be accurate for the posts that have lots of views.

which begs the question, when do we run the classification?  
if the views is important, we don't necessarily have to run the classification task when the post is created. it's ok to flag the post as long as it hasn't gone viral already.  
(Q: what's viral then?)

---

### 1.3 ML Objective

we treat the task as a classification problem (`harmful/benign`)

this will allow us to take action down stream.

> note, as we progress we'll refine further. for example, we may want to use a multi-task framework as opposed to a simple classification task depending on the ML system we're going to build.

we'll talk about loss function also later in the modelling section.

---

## Step 2 — High Level Design

the following is the starting point of our design.

<p align="center">
  <img src="assets/hld.png" alt="HLD" width="75%"/><br>
  <em>High Level Pipeline</em>
</p>

> post created → classification model → raw scores → calibration → actions

- ≥ 95% → delete  
- 70–95% → demote post  

---

## Step 3 — Data & Features

### Data

As we only have 50K labelled datasets, we need to augment it somehow. It's not nearly enough.

one way is to use open NSFW (not-safe for work) datasets (these are mostly images).  
although it's not available at a "post" level granularity (text + image), this is still useful.

we also could utilize some form of "semi-supervised" data:
- user reports

furthermore, we have lots of "unsupervised" data.  
we have tons of not harmful contents. perhaps we can figure out ways to incorporate them as signals for harmful/benign content.

for example, the comments on the posts could be a signal regarding if the post is harmful or not.

it's important to be creative here, and go beyond just the labeled data. but more importantly you need to show that you have a "hypothesis" regarding how the data is going to be utilized to improve the system downstream.

⚠️ don't spend too much time here as it'll have diminishing returns.

---

### Features

prioritize on most impactful features.

#### 1) content features
- texts
- images

#### 2) creator features
- age of the account  
- number harmful contents in the last N posts  
- user embeddings? (representation of user behavior)

#### 3) behavioral features
(only applicable if we're not just running classification at post creation)

- negative comments / views ratio  
- shares / view  

the hypothesis is that as the negative comments ratio increases it may be a signal for harmful content.

---

## Step 4 — Modeling

### Architecture 1

a simple approach is to build couple of classifiers:
- text classifier (BERT)
- image classifier (CNN)
- behavioral model (logistic regression)

then combine:
- max score or weighted average

although this is a "performant" model, it's far from optimal.

---

### Architecture 2

instead of taking the max score, we could feed those to a MLP.  
this may be beneficial to learn about the interactions about modalities.

questions to think about:
1) what if a post have multiple images?  
2) do we need to fine-tune the pre-trained models? if so, how?  

a shortcoming of this architecture is that it doesn't address the limited data problem.

---

### Architecture 4.3

A more advanced model architecture would be to use modern transformer-based multi-modal architecture.

<p align="center">
  <img src="assets/model.png" alt="model" width="75%"/><br>
  <em>Model Architecture Harmful/Benign</em>
</p>

we represent images as a sequence of patches and represent them like tokens from texts: a vision transformer (ViT) for processing image patches

this is a much better solution for several reasons:
1) transformer-based architectures have shown to be superior  
2) images & text don't change as much as behavioral features  
   - we can cache upstream representations  

---

### Multi-task Learning

this structure also can address the limited data problem.

we could incorporate supervisory data:
- report/views ratio as a signal

we could use a multi-task objective:
- harmful/benign  
- nudity  
- user reported  

example:
- post is .9 harmful, .85 pornographic 

This is much more beneficial as it also alludes why a certain content is harmful (is it violent? is it ...?).

<p align="center">
  <img src="assets/multi-task-mod.png" alt="final model" width="75%"/><br>
  <em>Multi-Task Architecture</em>
</p>

---

### Loss

Primary Task
`L_primary = BCE(y_true, y_pred) * min(log(1+views), c)`


Report Prediction
`L_reports = MSE(report_rate, predicted_report_rate)`


The final loss is a weighted sum of these components:
`L = α * L_primary + β * L_reports`

---

## Step 5 — Inference & Evaluation

the proposed transformer-based architecture is parameter-rich and requires significant GPU resources which could become costly fast.

we can optimize inference utilizing a multi-stage architecture.

<p align="center">
  <img src="assets/multi-stage-mod.png" alt="final model" width="95%"/><br>
  <em>Multi-Stage Multi-Task Architecture</em>
</p>

---

### Multi-stage Approach

we don't need to run our model on the vast majority of the content (that are benign)

hence, we could build a lightweight classification model (e.g., XGBoost) that determines if the heavy model should run.

this hopefully filters out most benign posts.


Note: the lightweight model may have false negatives. As a result, these "harmful contents" won't be passed over to our actual classifier.

we need a mechanism to handle this, otherwise recall will suffer.

For example, we could randomly pass over contents to the final classifier even if XGB didn't flag them.

---

### Calibration

> predicted score ≠ true probability.

we need calibration.

option:
- isotonic regression

---

### Evaluation

ROC-AUC may hurt due to class imbalance.

we use:
- PR-AUC  
- recall@precision95  

---

## Step 6 — Deep Dives

- how to train user embeddings?  
- adversarial issues (users changing behavior)  
- byte-level tokenization vs word-level  

---

## Strengths & Improvements

### Strengths
- strong problem framing
- alignment between business and ML objectives
- good use of multi-task learning
- practical system design (multi-stage + calibration)

### Improvements
- limited discussion on feedback loops
- adversarial handling not fully developed
