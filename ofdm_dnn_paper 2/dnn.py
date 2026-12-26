"""The paper's DNN (256-500-250-120-16), its training loop and BER evaluation."""
import queue
import threading
import time

import numpy as np

from config import N_IN, N_OUT
from ofdm import OFDMSim, features


def build_model(lr=1e-3, decay_steps=100_000, input_scale=1.0):
    import tensorflow as tf
    init = tf.keras.initializers.TruncatedNormal(stddev=0.1)

    def dense(n, act):
        return tf.keras.layers.Dense(n, activation=act, kernel_initializer=init, bias_initializer=init)

    layers = [tf.keras.layers.Input(shape=(N_IN,))]
    if input_scale != 1.0:
        layers.append(tf.keras.layers.Rescaling(input_scale))
    layers += [dense(500, "relu"), dense(250, "relu"), dense(120, "relu"), dense(N_OUT, "sigmoid")]
    model = tf.keras.Sequential(layers)
    sched = tf.keras.optimizers.schedules.ExponentialDecay(lr, decay_steps, 0.2, staircase=True)
    model.compile(optimizer=tf.keras.optimizers.RMSprop(sched), loss="mse")
    return model


def evaluate(sim, model, base, source, snr_db, n_frames, lo, hi, seed=123, chunk=20_000):
    """BER of the DNN / LS / MMSE on identical random frames (random bits + random channels)."""
    rng = np.random.default_rng(seed)
    sim = sim.clone(seed + 1)
    errs = {"DNN": 0, "LS": 0, "MMSE": 0}
    total = done = 0
    while done < n_frames:
        n = min(chunk, n_frames - done)
        bits, Yp, Yd = sim.batch(source, n, snr_db, rng)
        tgt = bits[:, lo:hi]
        if model is not None:
            pred = model.predict(features(Yp, Yd), batch_size=10_000, verbose=0)
            errs["DNN"] += int(np.sum((pred > 0.5) != (tgt > 0.5)))
        if base is not None:
            errs["LS"] += int(np.sum(base.ls(Yp, Yd, snr_db)[:, lo:hi] != tgt))
            errs["MMSE"] += int(np.sum(base.mmse(Yp, Yd, snr_db)[:, lo:hi] != tgt))
        total += tgt.size
        done += n
    return {k: v / total for k, v in errs.items()}


def train_dnn(scn, train_src, test_src, snr_db, args, verbose=True):
    """Train one network for one scenario at one SNR.  Training frames are generated on the fly
    (fresh random bits, channel and noise every step) by a background thread."""
    lo, hi = args.pred_start, args.pred_start + N_OUT
    model = build_model(args.lr, args.lr_decay_steps, args.input_scale)
    sim = OFDMSim(scn, args.pilot_dir, args.seed + 1)            # also used for monitoring BER
    q, stop = queue.Queue(maxsize=8), threading.Event()

    def producer(k):
        psim = OFDMSim(scn, args.pilot_dir, args.seed + 100 + k)
        rng = np.random.default_rng(args.seed + 200 + k)
        while not stop.is_set():
            bits, Yp, Yd = psim.batch(train_src, args.batch, snr_db, rng)
            item = (features(Yp, Yd), bits[:, lo:hi].astype(np.float32))
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for k in range(max(1, args.workers)):
        threading.Thread(target=producer, args=(k,), daemon=True).start()
    log_every = max(1, args.steps // 10)
    t0, run = time.time(), 0.0
    try:
        for step in range(1, args.steps + 1):
            x, y = q.get()
            run += model.train_on_batch(x, y)
            if verbose and (step % log_every == 0 or step == args.steps):
                ber = evaluate(sim, model, None, test_src, snr_db, 20_000, lo, hi)["DNN"]
                print(f"  [{scn.name} @ {snr_db:g} dB] step {step}/{args.steps}  "
                      f"loss {run / log_every:.4f}  test BER {ber:.4f}  ({time.time() - t0:.0f}s)", flush=True)
                run = 0.0
    finally:
        stop.set()
    return model
