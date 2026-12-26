# Deep learning channel estimation + detection for OFDM — reproduction of every figure

Python 3 / TensorFlow 2 (Keras) port of <https://github.com/haoyye/OFDM_DNN>, reorganised into one
script per paper figure. Paper: Ye, Li, Juang, *Power of Deep Learning for Channel Estimation and
Signal Detection in OFDM Systems*, IEEE WCL 2018 (<https://arxiv.org/abs/1708.08514>).
Tested with Python 3.13, TensorFlow 2.22, NumPy 2.x on CPU.

## Files

| File | Role (original counterpart) |
|---|---|
| `prepare_data.py` | join + extract the WINNER II dataset (`H_dataset.zip.001-004`) |
| `config.py` | constants, the 5 scenarios, run-size presets, shared command-line options |
| `channels.py` | dataset loader; synthetic channel generator (Fig. 7 only) |
| `ofdm.py` | OFDM simulator: pilots, CP / no CP, clipping, channel, noise (`utils.py`) |
| `baselines.py` | LS and MMSE estimators + detection (not in the original repo) |
| `dnn.py` | the 256-500-250-120-16 DNN, training loop, BER evaluation (`Train.py`) |
| `experiments.py` | SNR sweeps with model/result caching, plotting |
| `train.py` | train one network, one scenario, one SNR (`Main.py`) |
| `test.py` | test a trained network vs LS / MMSE on random frames (`Test.py`) |
| `fig3_pilots.py` ... `fig7_robustness.py` | one script per paper figure |
| `run_all.py` | runs Figs. 3-7 in turn |

## Which paper figure is which

| Paper figure | Script | What it shows |
|---|---|---|
| Fig. 1, 2 | — | network and system block diagrams (not simulation results) |
| Fig. 3 | `fig3_pilots.py` | BER vs SNR, DNN vs LS vs MMSE, 64 pilots and 8 pilots |
| Fig. 4 | `fig4_no_cp.py` | same without cyclic prefix |
| Fig. 5 | `fig5_clipping.py` | clipping noise, clipping ratio 1 (MMSE vs DNN) |
| Fig. 6 | `fig6_combined.py` | 8 pilots + no CP + clipping, with the ideal-condition DNN as reference |
| Fig. 7 | `fig7_robustness.py` | train on 24 paths / delay 16, test on other numbers of paths and max delays |

Fig. 7 caveat: the WINNER II generator is not in the repo, so Fig. 7 trains **and** tests on a synthetic
multipath generator (`channels.py`), and the mismatch values are our choice (the paper does not list them).
Figs. 3-6 use the real WINNER II channels.

## Setup

    pip install -r requirements.txt
    git clone https://github.com/haoyye/OFDM_DNN
    python prepare_data.py --zip_dir OFDM_DNN/H_dataset --out data          # one time, ~1.5 GB

## Run

    # everything (Figs. 3-7); pilots taken from the authors' repo
    python run_all.py --preset short --pilot_dir OFDM_DNN/DNN_Detection

    # a single figure
    python fig3_pilots.py --preset short --pilot_dir OFDM_DNN/DNN_Detection

    # one network, then test it
    python train.py --scenario p64 --snr 20 --pilot_dir OFDM_DNN/DNN_Detection
    python test.py  --scenario p64 --snr 20 --pilot_dir OFDM_DNN/DNN_Detection

Outputs: `results/figN_*.png`, `results/ber_*.csv`, trained models in `models/`.
Runs are **resumable**: finished SNR points and models are cached, so you can stop and restart.

### Run-size presets

| `--preset` | training steps per model | channel files (train/test) | test frames per point | use |
|---|---|---|---|---|
| `smoke` | 1,500 | 5 / 2 | 20,000 | check that everything runs (BER values are meaningless) |
| `short` (default) | 20,000 | 30 / 5 | 100,000 | quick look, ~10-15 min per model on 2 CPU cores |
| `medium` | 150,000 | 100 / 20 | 200,000 | clearer trends |
| `paper` | 1,000,000 | 300 / 100 | 500,000 | the authors' training length (20000 epochs x 50 batches) |

Any option overrides its preset (e.g. `--steps 60000 --snrs 10 20 30`). Fewer SNR points = proportionally less time.
Cost: one model is about `steps x 30 ms` on CPU. Figs. 3-7 need 5 scenarios x (number of SNRs) + 1 x (number of SNRs) models.

## Why the DNN can end up worse than MMSE here

1. **Much less training than the paper.** The authors train 1,000,000 steps; the default here is 20,000.
   In our tests (64 pilots, 20 dB) BER was still falling at 20,000 steps: 0.0356 (2k) -> 0.0077 (12k) -> 0.0060 (20k)
   versus LS 0.0057 and MMSE 0.0035. A learning-rate decay on the last steps lowered it to 0.0053.
2. **The MMSE baseline is strong.** It is given the exact channel statistics (correlation matrix and SNR) learned from
   the same channels, and for a Rayleigh-type channel with 64 pilots it is close to the best possible linear receiver.
   The paper itself only claims the DNN is *comparable* to MMSE with 64 pilots; its advantage appears with few pilots,
   no CP, clipping and mismatch (Figs. 3-6).
3. **One network per SNR, 16 bits each.** Like the original, each model is trained at one SNR and predicts 16 of 128 bits.
4. **Optimisation details.** Raw time-domain inputs are small (about 0.1-0.2), so learning starts slowly; `--input_scale 8`
   gave slightly faster learning in our tests (0.0057 vs 0.0060 at 20k steps). Defaults follow the paper (scale 1).

To approach the paper's curves use `--preset medium` or `paper` (a GPU machine helps the DNN step, but frame generation
runs on the CPU; `--workers N` adds generator threads).

## Notes

* Frame = one pilot OFDM block + one data block through the same channel; the DNN input is the time-domain received
  pilot + data blocks (256 numbers), the output the sigmoid probabilities of 16 payload bits (`--pred_start`).
* BER of all three receivers is computed on identical random frames, on the same 16 bits.
* LS: least squares at the pilots, linear interpolation if fewer than 64 pilots. MMSE: LMMSE over the pilots.
  Both detect with one-tap zero-forcing equalisation.
* SNR is set per frame from the received signal power, as in the authors' code.
