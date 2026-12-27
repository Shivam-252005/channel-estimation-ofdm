# CNN and LSTM receivers for OFDM

Two deep learning receivers that do channel estimation and signal detection together, tested on the same OFDM simulation as the DNN code (`ofdm_dnn.py`).

| File | Model | Based on |
|---|---|---|
| `cnn_ofdm.py` | CNN (residual network) | DeepRx |
| `lstm_ofdm.py` | LSTM | Pan et al. |

## Research papers

| Used for | Paper | Link |
|---|---|---|
| DNN (your base paper) | H. Ye, G. Y. Li, B.-H. Juang, "Power of Deep Learning for Channel Estimation and Signal Detection in OFDM Systems" | https://arxiv.org/abs/1708.08514 |
| CNN | M. Honkala, D. Korpi, J. M. J. Huttunen, "DeepRx: Fully Convolutional Deep Learning Receiver" | https://arxiv.org/abs/2005.01494 |
| LSTM | G. Pan, Z. Liu, W. Wang, M. Li, "A Signal Detection Scheme Based on Deep Learning in OFDM Systems" | https://arxiv.org/abs/2107.13423 |

Code and channel dataset of the base paper: https://github.com/haoyye/OFDM_DNN

## Common setup

- 64 subcarriers, cyclic prefix (CP) of 16, QPSK
- One pilot block followed by one data block (128 bits)
- Channels from `H_dataset`: files 1-300 are for training, 301-400 for testing. The results here use 30 training and 5 test files.
- Baselines: LS and MMSE
- Metric: bit error rate (BER) on the same 16 bits (bits 16-31) as the DNN

## How to run

```bash
pip install numpy "tensorflow>=2.16" matplotlib

# once: join and extract the channel dataset
python cnn_ofdm.py prepare --zip_dir OFDM_DNN/H_dataset --out data

# Figs. 3-7 (use lstm_ofdm.py the same way)
python cnn_ofdm.py all --preset short --data_dir data --pilot_dir OFDM_DNN/DNN_Detection
```

Models are saved in `models/`, and tables and figures in `results/`. A saved model is reused on the next run; add `--retrain` after changing the code or settings.

| Preset | CNN steps | LSTM steps | Training files | Test frames per SNR |
|---|---|---|---|---|
| smoke | 100 | 500 | 5 | 20,000 |
| short (used here) | 2,500 | 10,000 | 30 | 100,000 |
| medium | 10,000 | 30,000 | 100 | 200,000 |
| paper | 30,000 | 100,000 | 300 | 500,000 |

Fig. 7 here was made with 40,000 test frames: `fig7 --num_test 40000`.

## The CNN (`cnn_ofdm.py`)

A convolutional network treats the received signal as a small image: 2 OFDM symbols × 64 subcarriers.

**Input** (6 channels): real and imaginary parts of
1. the received signal after the FFT,
2. the known pilots,
3. the raw channel estimate (received × conjugate of pilot).

**Network**
1. A 3×3 convolution with 32 channels.
2. 11 residual blocks. Each has two rounds of batch normalisation, ReLU and depthwise separable convolution. Dilation lets a block look across distant subcarriers.
3. A 1×1 convolution that gives 2 bit probabilities per subcarrier, keeping only the data symbol.

**Output:** all 128 bits. **Size:** 63,074 parameters.

**Training:** binary cross-entropy, LAMB optimiser, learning rate 0.01 with warm-up and linear decay, weight decay 0.0001, batch 64. Each frame gets a random SNR from -4 to 32 dB.

## The LSTM (`lstm_ofdm.py`)

**Input:** 256 numbers (real and imaginary parts of the received pilot and data blocks in the time domain), given as one time step.

**Network:** 8 small LSTMs side by side, one per subcarrier. Each has 16 hidden units followed by a 2-output sigmoid layer.

**Output:** 16 bits. **Size:** 140,048 parameters in total.

**Training:** binary cross-entropy with a small L2 penalty (0.000001), Adam, learning rate 0.01 reduced by 10× at 60% and again at 85% of training, gradient clipping at 1, batch 1000, fixed SNR of 20 dB.

Because there is only one time step, the LSTM's memory has nothing to carry from one step to the next. It works like a gated fully connected layer.

## What is different

### CNN, LSTM and DNN

| | DNN (`ofdm_dnn.py`) | CNN | LSTM |
|---|---|---|---|
| Layers | Fully connected 256-500-250-120-16 | 11 residual convolution blocks | 8 × (LSTM 16 + 2 outputs) |
| Input | Time-domain samples | Frequency-domain grid and raw channel estimate | Time-domain samples |
| Bits predicted | 16 | 128 | 16 |
| Loss | Mean squared error | Binary cross-entropy | Binary cross-entropy + L2 |
| Optimiser | RMSprop | LAMB | Adam |
| Training SNR | One network per SNR | One network for mixed SNR | One network at 20 dB |

The CNN also gets more help from its input, because the FFT and the raw channel estimate are computed for it. The comparison is therefore between whole receiver designs, not only layer types.

### Original papers compared with this code

| | DeepRx paper | `cnn_ofdm.py` |
|---|---|---|
| System | 312 subcarriers, 14 symbols, 2 receive antennas | 64 subcarriers, 2 symbols, 1 antenna |
| Modulation | Trained with 16-QAM | QPSK |
| Channels | 3GPP CDL and TDL models | `H_dataset` |
| Network width | 64-256 channels | 32 channels (the paper's small variant; `--width full` selects the large one) |
| Training | About 30,000 steps, batch 80 | 2,500 steps, batch 64 |

| | Pan et al. paper | `lstm_ofdm.py` |
|---|---|---|
| Channel | 3GPP TR 38.901 | `H_dataset` |
| Modulation | QPSK and 16-QAM | QPSK |
| Hidden units | 16 | 16 in each of 8 LSTMs |
| Number of layers, output layer | Not stated | One LSTM layer, sigmoid output |
| L2 strength | Not stated | 0.000001 (0.0001 stopped it learning) |
| Training length | 100 epochs | 10,000 steps |

A single LSTM with 16 units and 16 outputs only reached a BER of about 0.2 at 20 dB, so it was split into 8.

## Results

BER at 20 dB (lower is better):

| Case | Figure | CNN | LSTM | MMSE | LS |
|---|---|---|---|---|---|
| 64 pilots | 3 | 0.0039 | 0.0042 | 0.0035 | 0.0057 |
| 8 pilots | 3 | 0.0070 | 0.0105 | 0.0097 | 0.0455 |
| No CP | 4 | 0.0075 | 0.0098 | 0.0159 | 0.0248 |
| Clipping | 5 | 0.0051 | 0.0058 | 0.0049 | 0.0081 |
| 8 pilots, no CP, clipping | 6 | 0.0275 | 0.0395 | 0.0477 | 0.0820 |

- The CNN has a lower BER than the LSTM in all five cases.
- The LSTM is behind MMSE at 25-30 dB with 64 pilots, 8 pilots and clipping. Training only at 20 dB is the likely reason.
- Fig. 7 (channel mismatch, synthetic channels): changing the number of paths has little effect. With a delay of 20, longer than the CP, the BER at 25 dB is 0.0046 for the CNN, 0.0139 for the LSTM and 0.0134 for MMSE.

## Limits

- These are short training runs, not paper-length ones.
- The DNN was not run here, so there are no DNN numbers in the results. Run `ofdm_dnn.py --preset short` to compare Figs. 3-6.
- Each result comes from one training run with one random seed.
