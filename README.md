# TypePrint

TypePrint is a keystroke-dynamics prototype built for the Neural Networks and Fuzzy Logic course at Bahria University Islamabad. It tests whether the way someone types a known passphrase can help distinguish the enrolled typist from another person who knows the same phrase.

The browser measures how long keys are held and the time between consecutive key presses. A neural network, a fuzzy system, and a hybrid score the same attempt. The app shows each model's decision and uses the hybrid for the final typing-rhythm check.

## Run the demo

Use Python 3.10 or later and a browser on a computer with a physical keyboard. The launcher below uses Bash on macOS or Linux.

```bash
git clone https://github.com/hassam-cheemaa/TypePrint.git
cd TypePrint
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-demo.txt
./start_demo.sh --port 8770
```

Open [http://127.0.0.1:8770/](http://127.0.0.1:8770/). The repository includes the trained live model and built React assets, so this path requires no dataset download, Node.js, or model training. Press **Ctrl+C** in the terminal to stop the server.

### Enroll and verify

1. Open **Enroll profile**, enter a display name, and choose a 6–24-character demo passphrase.
2. Type the phrase eight times on the same keyboard. Type naturally and release the last key before saving each sample.
3. Open **Verify attempt**, select the profile, and type the same phrase. A wrong passphrase skips rhythm scoring.
4. Compare the model scores with their cutoffs. Use **Key holds**, **Key intervals**, and **Recent attempts** to inspect the results.

Use a passphrase created for the demo. TypePrint is an educational prototype designed to run locally on loopback. Changes in typing pace, keyboard, or posture can affect the result.

## How scoring works

| Model | Input and decision |
| --- | --- |
| Neural network | Uses an eight-unit hidden layer to score four features: mean and 85th-percentile deviations for key holds and intervals. |
| Fuzzy system | Applies rules to close, moderate, and far deviations from the enrolled timing profile. |
| Hybrid | Combines 60% of the neural score with 40% of the fuzzy score. Its cutoff determines the final rhythm decision. |

Six of the eight enrollment samples build a per-position timing profile. The last two help calibrate how much the profile can vary. Each model uses its own validation-selected cutoff. The 0–100 display values are match scores.

SQLite stores the profile, salted scrypt passphrase verifier, enrollment timings, and attempt outcomes at `data/local/typeprint.sqlite3`. The repository ignores this directory. Pass `--db /path/to/demo.sqlite3` to the launcher to use a separate local database.

## Benchmark results

The live scorer was evaluated offline on the [CMU Keystroke Dynamics Benchmark](https://roymaxion.github.io/projects/keystroke-benchmark/benchmark-data-set.html) using a shared fixed phrase. Training, threshold selection, and test participants were disjoint. The test contained **2,340 balanced attempts** against **10 held-out enrolled profiles**.

| Model | Accuracy | False accept rate | False reject rate |
| --- | ---: | ---: | ---: |
| Neural network | 74.5% | 33.3% | 17.6% |
| Fuzzy system | 70.9% | 46.3% | 11.8% |
| Hybrid | 74.0% | 36.7% | 15.3% |

The false accept rate is the share of other-typist attempts accepted. The false reject rate is the share of genuine attempts declined. These rates apply to the fixed-phrase benchmark. Accuracy on arbitrary live passphrases and different keyboards remains unmeasured. See the [metrics artifact](results/metrics/typeprint_live_cmu.json) and the [earlier offline experiment audit](docs/AUDIT.md) for the separate notebook evaluation.

## Development and reproducibility

| Path | Purpose |
| --- | --- |
| [`app/`](app/) | Python HTTP server, SQLite persistence, and live scoring |
| [`app/frontend/`](app/frontend/) | React source and bundled browser build |
| [`notebooks/`](notebooks/) | Data preparation, neural, fuzzy, and hybrid experiments |
| [`models/`](models/) | Trained weights and model configuration |
| [`scripts/`](scripts/) | Training, benchmarking, and verification |
| [`results/`](results/) | Benchmark summaries, figures, and prediction artifacts |

**Test the local demo**

```bash
.venv/bin/python -B scripts/test_live.py
```

This covers enrollment, SQLite persistence, matching and non-matching passphrases, and model agreement and disagreement.

**Rebuild the frontend**

Use Node.js 20.19+ or 22.12+. From the project root:

```bash
npm --prefix app/frontend ci
npm --prefix app/frontend run build
```

**Reproduce the research experiments**

1. Install the notebook and research dependencies with `.venv/bin/python -m pip install -r requirements.txt`.
2. Download the original CSV from the [CMU dataset page](https://roymaxion.github.io/projects/keystroke-benchmark/benchmark-data-set.html) and save it as `data/raw/DSL-StrongPasswordData.csv`.
3. Run [`01_Data_Exploration.ipynb`](notebooks/01_Data_Exploration.ipynb) to generate the local splits in `data/processed/`. Run notebooks 02–04 for the original experiments.
4. To verify the checked-in offline artifacts, run `.venv/bin/python -B scripts/audit.py`. To retrain the live scorer, run `.venv/bin/python -B scripts/train_live.py`. Training updates the model and its metrics file.

## Credits

Developed by Fabiha Mazhar, Muhammad Hassam Cheema, and Quratulain as a Neural Networks and Fuzzy Logic course project at Bahria University Islamabad.

Benchmark data and protocol are credited to Kevin S. Killourhy and Roy A. Maxion, *Comparing Anomaly-Detection Algorithms for Keystroke Dynamics*, DSN 2009. See the [authors’ dataset and citation page](https://roymaxion.github.io/projects/keystroke-benchmark/benchmark-data-set.html).
