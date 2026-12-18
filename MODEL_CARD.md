# QualityPilot AI model card

## Default detector

- **Name:** ReferenceDifferenceDetector
- **Type:** Explainable classical computer-vision baseline
- **Inputs:** Candidate component image and a golden reference image
- **Outputs:** Changed-pixel area score, bounding boxes, severity bucket
- **Assumptions:** Same component recipe, camera, lighting, focus, and approximate alignment
- **Known limitations:** Sensitive to illumination changes, pose shifts, camera movement, reflections, and benign surface variation. The heuristic region confidence is not a calibrated probability.

## Optional detector

- **Name:** ConvAutoencoder + AutoencoderAnomalyDetector
- **Type:** Convolutional reconstruction model (PyTorch)
- **Training data:** Normal-only images from one component family and stable inspection setup
- **Calibration:** Pixel reconstruction-error threshold estimated at the 99.5th percentile of training normal-image errors
- **Inference:** Pixels exceeding the threshold form candidate anomalous regions
- **Known limitations:** Requires a representative normal dataset and separate labelled validation. A small training set can overfit; camera or product-recipe changes may invalidate the threshold.

## Required evaluation before real use

Evaluate with a held-out dataset covering expected defect types, good-part variation, shifts, lighting, and camera conditions. Report precision, recall, false-accept rate, false-reject rate, and per-defect performance. Have qualified quality engineers define acceptance criteria and approve dispositions. No model in this repository is certified for production decisions.
