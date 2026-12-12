# BA-MLP: Bat Algorithm-Optimized Multilayer Perceptron

Simple Python implementations of a Multilayer Perceptron (MLP) whose weights and
biases are optimized by the **Bat Algorithm (BA)** instead of back-propagation,
for **classification** and **regression**. The code follows the Google Colab
notebook used for the experiments in the paper *"Bat Algorithm-Optimized
Multilayer Perceptron (BA-MLP) for Intrusion Detection in Internet of Things
Networks"* (submitted to the Indonesian Journal on Computing, Indo-JC).

| File | Task | Output layer | Loss minimized by BA |
|---|---|---|---|
| `bamlp_classification.py` | multiclass classification | softmax | categorical cross-entropy |
| `bamlp_regression.py` | regression | linear | mean squared error |

Each bat is one flattened MLP weight vector (one hidden ReLU layer).

## Usage

```bash
pip install -r requirements.txt

python bamlp_classification.py                  # synthetic 3-class data
python bamlp_classification.py RT_IOT2022.csv   # RT-IoT2022 experiment of the paper
python bamlp_regression.py                      # scikit-learn diabetes data
```

The RT-IoT2022 dataset is available from the UCI Machine Learning Repository
(<https://doi.org/10.24432/C5P338>). The script keeps the Thing_Speak,
DOS_SYN_Hping and ARP_poisioning classes (dataset spelling), uses at most 2000
samples per class, a stratified 80/20 split, one-hot encodes `service` and
standardizes the numeric features.

## Bat Algorithm

For bat *i* at iteration *t*, with global best *x\**:

```
f_i   = f_min + (f_max - f_min) * beta,       beta ~ U(0, 1)
v_i   = v_i + (x* - x_i) * f_i
x_new = x_i + v_i
if rand > r_i:  x_new = x* + A_i * eps,        eps ~ N(0, I)
accept x_new if loss(x_new) < loss(x_i) and rand < A_i, then
A_i   = 0.9 * A_i
r_i   = r0 * (1 - exp(-0.9 * t))
```

Defaults: 30 bats, 100 iterations, f in [0, 2], A0 = 0.5, r0 = 0.5, weights
initialized as 0.1 * N(0, 1), seed 42.

## Citation

If you use this code, please cite the paper and, if relevant, this repository.

### IEEE

[1] B. M. Faza, R. Darmawan, R. P. Purba, Z. P. Basuki, S. Gajula, A. G. Putrada, A. S. D. Kurniasari, and G. M. Firdaus, "Bat Algorithm-Optimized Multilayer Perceptron (BA-MLP) for Intrusion Detection in Internet of Things Networks," *Indonesian Journal on Computing (Indo-JC)*, 2026, submitted.

[2] B. M. Faza, R. Darmawan, R. P. Purba, Z. P. Basuki, S. Gajula, A. G. Putrada, A. S. D. Kurniasari, and G. M. Firdaus, "Bat Algorithm-Optimized Multilayer Perceptron (BA-MLP) for Intrusion Detection in Internet of Things Networks," GitHub repository, 2026. [Online]. Available: https://github.com/citirg/ba-mlp

### BibTeX

```bibtex
@article{faza2026bamlp,
  title   = {Bat Algorithm-Optimized Multilayer Perceptron ({BA-MLP}) for Intrusion Detection in Internet of Things Networks},
  author  = {Faza, Binar Muhammad and Darmawan, Rizky and Purba, Riyan Permana and Basuki, Zuhri Pratisto and Gajula, Sreenivasulu and Putrada, Aji Gautama and Kurniasari, Andi Shafira Dyah and Firdaus, Gian Maxmillian},
  journal = {Indonesian Journal on Computing (Indo-JC)},
  year    = {2026},
  note    = {Submitted}
}

@misc{faza2026bamlpcode,
  title        = {Bat Algorithm-Optimized Multilayer Perceptron ({BA-MLP}) for Intrusion Detection in Internet of Things Networks},
  author       = {Faza, Binar Muhammad and Darmawan, Rizky and Purba, Riyan Permana and Basuki, Zuhri Pratisto and Gajula, Sreenivasulu and Putrada, Aji Gautama and Kurniasari, Andi Shafira Dyah and Firdaus, Gian Maxmillian},
  howpublished = {GitHub repository},
  year         = {2026},
  url          = {https://github.com/citirg/ba-mlp}
}
```

The volume, issue, pages, and DOI will be added after publication.

## License

MIT — see [LICENSE](LICENSE).
