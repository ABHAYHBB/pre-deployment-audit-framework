A PRE-DEPLOYMENT AUDITING FRAMEWORK FOR DETECTING CONFOUNDED
DECISION-MAKING IN IMAGE-BASED DIAGNOSTIC MODELS
======================================================================

Authors: Abhay Kumar Pathak, Mrityunjay Chaubey, Manjari Gupta

This repository contains the code for the auditing framework described in the
paper. The framework examines which image regions a trained classifier relies
on across a cohort of images, and tests this by masking those regions.


1. METHOD
----------------------------------------------------------------------
Stage I    Relevance maps from four operators: Grad-CAM++, Integrated
           Gradients, Occlusion Sensitivity and Layer-wise Relevance
           Propagation (LRP).
Stage II   One image-to-image agreement network per operator, combined into
           a single consensus network with equal weights.
Stage III  Spectral partitioning of the consensus network into reasoning
           modes, with spatial descriptors for each mode.
Stage IV   Masking of the image periphery and of the image centre, followed
           by a repeat of Stages I to III.

The audited model is a four-class chest-radiograph classifier with a frozen
VGG16 base (COVID-19, Lung Opacity, Normal, Viral Pneumonia).


2. FILES
----------------------------------------------------------------------
audit_framework.py   Training, evaluation and the four audit stages
requirements.txt     Python packages
README.txt           This file


3. INSTALLATION
----------------------------------------------------------------------
Python 3.13 and TensorFlow 2.21.0 were used.

    pip install -r requirements.txt

The ImageNet weights of VGG16 are downloaded by Keras on the first run.


4. DATA
----------------------------------------------------------------------
Download the COVID-19 Radiography Database from Kaggle:

    https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

Place it next to the script with this structure:

    COVID-19_Radiography_Dataset/
        COVID/images/
        Lung_Opacity/images/
        Normal/images/
        Viral Pneumonia/images/

The images are not included in this repository. Please follow the terms of
use of the database.


5. USAGE
----------------------------------------------------------------------
Step 1. Train and evaluate the classifier:

    python audit_framework.py train --data COVID-19_Radiography_Dataset

Step 2. Run the audit on 100 test images (25 per class):

    python audit_framework.py audit --model outputs/best_model.keras

A quick trial with fewer images and coarser settings:

    python audit_framework.py audit --n-images 40 --ig-steps 10 --stride 32 --out outputs/trial

All options are listed with:

    python audit_framework.py train --help
    python audit_framework.py audit --help

The audit is slow on a CPU, mainly because of Occlusion Sensitivity and
Integrated Gradients. A GPU is used automatically if TensorFlow finds one.


6. MAIN SETTINGS
----------------------------------------------------------------------
Random seed               42
Data split                70/15/15, image level, stratified by class
Input                     224 x 224 x 3, VGG16 preprocessing
Training                  Adam (1e-4), batch size 8, up to 10 epochs, class
                          weights, early stopping on validation loss
Grad-CAM++                layer block5_conv3
Integrated Gradients      50 steps, black baseline
Occlusion Sensitivity     patch 32, stride 16, black fill
LRP                       z+/epsilon rule, epsilon = 1e-6
Relevance grid            32 x 32
Nearest neighbours        --k 15
Kernel bandwidth rank     --kappa 15
Kernel bandwidth          --bandwidth paper (median squared distance) or
                          --bandwidth distance (median distance)
Operator weights          --op-weights 1 1 1 1
Maximum number of modes   --k-max 8
Minimum mode size         --n-min 5
Labelling margin          --eta 0.05
Peripheral mask           band of 0.12 of the image side (27 pixels)
Central mask              square of 0.60 of the image side (134 pixels)


7. OUTPUTS
----------------------------------------------------------------------
outputs/
    best_model.keras              Trained classifier
    performance.csv               Metrics for all splits; 95% confidence
                                  intervals for test accuracy and AUC
    test_per_class_metrics.csv    Class-wise test metrics
    test_confusion_matrix.csv     Test confusion matrix
    test_probabilities.csv        Test-set class probabilities
    history.csv                   Training history
    *_metadata.csv                Image lists of the three splits

outputs/audit/
    condition_summary.csv         Comparison of the three conditions
    audit_report.json             Decision criteria, eigenvalues, number of
                                  connected components, settings used

outputs/audit/<condition>/        original, periphery_ablated,
                                  centre_ablated
    mode_profile.csv              Description of each reasoning mode
    class_by_mode.csv             Number of images per class and mode
    image_level.csv               Mode and prediction for each image
    ablation_effect.csv           Score drop and flip rate with 95%
                                  confidence intervals (masked conditions)
    evidence.npz                  Relevance maps and consensus network
    signatures.png                Mean relevance map of each mode
    eigenvalues.png               Spectrum of the consensus network


8. NOTES
----------------------------------------------------------------------
- The labels "anatomically grounded" and "periphery-driven" describe the
  position of relevance in the image. They do not show that a region is
  anatomical or artefactual.
- The data are split by image, because the image files carry no patient
  identifier.
- Criterion 4 of the decision rule (equal-area control mask) is not
  implemented and is reported as "not evaluated".
- Small numerical differences can occur between hardware and library versions.
- This code is for research only and is not intended for clinical use.


9. CONTACT
----------------------------------------------------------------------
Mrityunjay Chaubey    mrityunjay.chaubey@ddn.upes.ac.in
Manjari Gupta         manjari@bhu.ac.in
