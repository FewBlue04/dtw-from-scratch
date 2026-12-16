# Dynamic Time Warping from Scratch

Dynamic Time Warping (DTW) measures how similar two recordings are after stretching and squeezing the time axis so that matching parts line up. This project implements DTW from scratch in Python, checks it against the [tslearn](https://github.com/tslearn-team/tslearn) library, and tests whether it beats Euclidean distance in k-nearest neighbors (k-NN).

![Two recordings of the same gesture. Euclidean distance pairs equal time steps and gives 7.0. DTW lines up the matching parts and gives 0.7.](figures/report_hook.png)

**Try it in your browser:** the [DTW Playground](https://fewblue04.github.io/DTW-teaching-tool/) lets you draw two curves and fill in the DTW grid yourself ([source](https://github.com/FewBlue04/DTW-teaching-tool)).

## Results

Test accuracy on two datasets with fixed train/test splits:

| Method | UWaveGestureLibraryX | ItalyPowerDemand |
|---|---|---|
| Euclidean 1-NN | 0.7393 | 0.9553 |
| DTW 1-NN, no window | 0.7275 | 0.9504 |
| DTW 1-NN, 10% window | 0.7739 | 0.9524 |
| DTW 1-NN, 5% window | 0.7783 | 0.9543 |
| Euclidean k-NN, tuned | 0.7393 (k=1) | 0.9563 (k=3) |
| DTW k-NN, tuned | 0.7755 (window 32, k=5) | 0.9563 (window 0, k=3) |

- **DTW helps when timing varies.** On UWave, where people make the same gesture at different speeds, tuned DTW makes about 14% fewer errors than Euclidean distance.
- **It needs a moderate window.** With no limit on warping, DTW is no better than Euclidean distance.
- **It doesn't help when series are already aligned.** On ItalyPowerDemand, cross-validation chose a window of 0, which is the same as Euclidean distance.
- **It is slow.** On UWave, DTW took about 5,000 to 25,000 times longer per query than vectorized Euclidean distance.

![UWave cross-validation accuracy at each window size. Accuracy peaks at a 10% window and falls with no warping or unlimited warping.](figures/report_window_cv.png)

The window and k were chosen by 5-fold cross-validation on the training set only.

## Setup

You need Python 3.10 or newer. It was developed on Python 3.13 on Windows 10. No GPU is needed.

```bash
git clone https://github.com/FewBlue04/dtw-from-scratch.git
cd dtw-from-scratch
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the results

Run these in order from the repository root. Times are from a 2-core, 4-thread laptop (Intel Core i5-6300U).

1. `python src/data.py` downloads both datasets into `data/raw/` (about 22 MB).
2. `python src/dtw.py` runs two hand-checked examples. It should print `0.0` and `1.0`.
3. `python src/verify_dtw.py` compares this DTW with tslearn on 100 random pairs per dataset and window. Every line should say PASS.
4. `python src/baseline_euclidean.py` runs the Euclidean k-NN baseline.
5. `python src/run_experiments.py` runs the fixed-window 1-NN experiments. (about 16 to 20 minutes)
6. `python src/tune.py` picks the window and k, then runs the test set. (about 17 minutes)
7. `python figures/make_report_figures.py` draws the figures from the saved results.

The outputs of steps 5 and 6 are already in `results/`, so you can skip them and still run step 7. Accuracies should match the table; timings will differ.

## Use the distance in your own code

From the `src/` folder:

```python
import numpy as np
from dtw import dtw_distance

a = np.array([1.0, 3.0, 1.0, 1.0])
b = np.array([1.0, 1.0, 3.0, 1.0])

dtw_distance(a, b)      # 0.0: the peaks line up
dtw_distance(a, b, 0)   # 2.83: a window of 0 is Euclidean distance
```

## Files

- `src/dtw.py`: the from-scratch DTW distance.
- `src/knn_dtw.py`: the 1-NN predictor and the k-NN vote.
- `src/data.py`: downloads and loads the datasets.
- `src/verify_dtw.py`: checks the DTW against tslearn.
- `src/baseline_euclidean.py`: the Euclidean k-NN baseline.
- `src/run_experiments.py`: the fixed-window experiments.
- `src/tune.py`: cross-validation over window and k, then the test run.
- `figures/`: the figure scripts and the figures.
- `results/`: the CSV results and saved test predictions.

## Limitations

- The experiments use two datasets, one fixed split each, and only the X axis of the UWave recordings.
- UWave has only 8 participants, and each one appears in both the training and test sets, so these scores don't show how well it works on a new person.
- The code uses no lower bounds or early stopping, which are the usual ways to speed DTW up.

## Sources

**Data.** The datasets are not stored in this repository. `src/data.py` downloads them from [timeseriesclassification.com](https://www.timeseriesclassification.com).

- H. A. Dau et al., "The UCR time series archive," *IEEE/CAA J. Autom. Sinica*, vol. 6, no. 6, pp. 1293–1305, 2019.
- UWaveGestureLibraryX: J. Liu, L. Zhong, J. Wickramasuriya, and V. Vasudevan, "uWave: Accelerometer-based personalized gesture recognition and its applications," *Pervasive Mob. Comput.*, vol. 5, no. 6, pp. 657–675, 2009.
- ItalyPowerDemand: E. Keogh, L. Wei, X. Xi, S. Lonardi, J. Shieh, and S. Sirowy, "Intelligent icons: Integrating lite-weight data mining and visualization into GUI operating systems," in *Proc. IEEE ICDM*, pp. 912–916, 2006.

**Algorithm.** The DTW recurrence and warping window come from H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 26, no. 1, pp. 43–49, 1978.

**Libraries.** NumPy, SciPy, Numba (compiles the DTW loops), scikit-learn (baseline, folds and metrics), matplotlib (figures), and tslearn (only to check the DTW). No code was copied from another repository.

## Credits and AI use

Built by Matthew Dietsch for CMSI 5350 (Machine Learning) at Loyola Marymount University, Fall 2026.

I wrote the DTW function, the k-NN code and the tuning functions, with Claude (Anthropic) as a tutor and code checker. Claude added the Numba compilation and the loop that visits only cells inside the window, and wrote the data loader, the baseline, the verification and experiment scripts, the figure scripts and most of this README.

## License

The code is under the [MIT License](LICENSE). The license does not cover the UCR datasets, which belong to their authors.
