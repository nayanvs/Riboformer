import os
import random
import numpy as np

# ------------------------------------------------------------------
# 1. SET SEEDS BEFORE TF IS INITIALIZED OR IMPORTS ACCUMULATE
# ------------------------------------------------------------------
SEED = 42

# NOTE: setting PYTHONHASHSEED here has no effect on *this* process --
# CPython reads it once at interpreter startup, before any of our code
# runs. Left here as documentation of the intended seed; to actually
# fix Python's hash randomization, export it in the shell/submit script
# before invoking python, e.g.:
#     PYTHONHASHSEED=42 python training.py ...
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'

random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

# TF_DETERMINISTIC_OPS only covers a whitelist of ops on older TF
# versions. enable_op_determinism() (TF >=2.8) is the more complete
# switch -- wrapped in try/except so this still runs on older installs.
try:
    tf.config.experimental.enable_op_determinism()
except AttributeError:
    print("tf.config.experimental.enable_op_determinism() not available "
          "in this TensorFlow version; relying on TF_DETERMINISTIC_OPS only.")

import argparse
from config import Config
from model import Riboformer

def main():
    
    parser = argparse.ArgumentParser(
            description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter
        )

    test = parser.add_argument_group(title = 'Test parameters',
                                     description = 'Parameters for testing model')
    test.add_argument('-e', '--epoch', default = 10, type = int, 
                      help = 'epoch number for model training')
    test.add_argument('-b', '--batch', default = 64, type = int, 
                      help = 'batch size for model training')
    test.add_argument('-s', '--split', default = 0.7, type = float,
                      help = 'proportion for the training dataset')
    test.add_argument('-l', '--learning', default = 0.0005, type = float, 
                      help = 'learning rate for model training')
    test.add_argument('-save', '--save', action = 'store_true', 
                      help = 'Save the model and training results')

    run = parser.add_argument_group(title = 'Prediction parameters',
                                    description = 'Parameters for Prediction using model')
    run.add_argument('-o', '--output_h5', default = 'cm_mg_model2', help = 'Output keras model')
    run.add_argument('-i', '--input_folder', default = 'GSE119104_Mg_buffer', help='Input data folder')

    args = parser.parse_args()
    
    # Initiate the model & the model configs
    model_config = Config()
    model = Riboformer(model_config)
    
    wsize = model_config.wsize

    print("--------------------------------------------------\nData loading")

    path = os.getcwd()
    parpath = os.path.dirname(path)
    datapath = os.path.join(parpath, 'datasets', args.input_folder) + '/'
    print(f"Current directory: {datapath}")

    all_files = os.listdir(datapath)
    
    # Use sorted() so file resolution is 100% deterministic on Linux
    # (os.listdir order is filesystem-dependent and not guaranteed stable,
    # which is what caused Run 1 vs Run 2 to silently pick different files)
    xc_files = sorted([f for f in all_files if f.endswith('xc.txt')])
    yc_files = sorted([f for f in all_files if f.endswith('yc.txt')])

    if len(xc_files) < 1 or len(yc_files) < 1:
        print("Training data not found. Please use data_processing.py to generate the input dataset.")
        return

    if len(xc_files) > 1 or len(yc_files) > 1:
        print("Multiple training datasets exist. Using first sorted file.")

    # Audit trail: log exactly which files fed this run, so every .out
    # log is self-documenting about which processed dataset was used.
    print(f"Using input files: {xc_files[0]}, {yc_files[0]}")

    x_c = np.loadtxt(datapath + xc_files[0], delimiter="\t")
    y_c = np.loadtxt(datapath + yc_files[0], delimiter="\t")

    x_c[:, :wsize] = x_c[:, :wsize]/100 - 5
    y_c = y_c/100 - 5
    
    data_size = x_c.shape[0]
    num_train = int(args.split * data_size)
    num_val = (data_size - num_train) // 2

    # Shuffling uses np.random.permutation, which is deterministically
    # seeded above (SEED = 42)
    indices = np.random.permutation(data_size)
    training_idx, test_idx, val_idx = np.split(indices, [num_train, num_train + num_val])

    x_train, y_train = x_c[training_idx], y_c[training_idx]
    x_val, y_val = x_c[val_idx], y_c[val_idx]
    x_test, y_test = x_c[test_idx], y_c[test_idx]

    print(len(x_train), "Training sequences")
    print(len(x_val), "Validation sequences")
    print(len(x_test), "Testing sequences")

    x_train = [x_train[:, -wsize:], x_train[:, :wsize]]
    x_test = [x_test[:, -wsize:], x_test[:, :wsize]]
    x_val = [x_val[:, -wsize:], x_val[:, :wsize]]

    starter_learning_rate = args.learning
    decay_steps = args.epoch * data_size / args.batch

    learning_rate_fn = tf.keras.optimizers.schedules.CosineDecay(
        starter_learning_rate,
        decay_steps,
        alpha = 0.0
    )

    opt = tf.keras.optimizers.Adam(learning_rate = learning_rate_fn)
    model.compile(optimizer = opt, loss = "mean_squared_error", metrics = ["accuracy"])

    print("--------------------------------------------------\ntraining")

    # patience = args.epoch means this can never actually trigger an
    # early stop (training can't go args.epoch rounds without improving
    # and still have epochs left to run) -- it exists purely so
    # restore_best_weights=True fires at on_train_end, loading the
    # weights from whichever epoch had the lowest val_loss instead of
    # just whatever the last epoch happened to leave behind.
    best_weights_cb = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        mode='min',
        patience=args.epoch,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        x_train, 
        y_train,
        batch_size = args.batch, 
        epochs = args.epoch,
        validation_data = (x_val, y_val),
        callbacks = [best_weights_cb],
        verbose = 1,
    )

    val_loss_per_epoch = history.history['val_loss']
    best_epoch = val_loss_per_epoch.index(min(val_loss_per_epoch)) + 1
    print(f"Best epoch by val_loss: {best_epoch}/{args.epoch} (weights restored to this epoch)")
    
    predict_test = model.predict(x_test).reshape(-1)
    predict_train = model.predict(x_train).reshape(-1)

    # y_test and predict_test length equals len(test_idx), not num_val
    model_results = np.zeros((len(y_test), 2))
    model_results[:, 0] = y_test
    model_results[:, 1] = predict_test

    # Save predictions
    if args.save:
        np.savetxt(datapath + 'model_prediction.txt', model_results, delimiter = '\t')

    # Output correlations
    corr = np.corrcoef(predict_test, y_test)[0, 1]
    print("model prediction", corr)
    
    corr = np.corrcoef(predict_train, y_train)[0, 1]
    print("model training", corr)
    
    corr = np.corrcoef(x_test[1][:, wsize//2], y_test)[0, 1]
    print("original correlation", corr)

    # Save model output
    if args.save:
        # Ensure models output directory exists before saving
        models_dir = os.path.join(parpath, "models")
        os.makedirs(models_dir, exist_ok=True)
        model.save(os.path.join(models_dir, args.output_h5), save_format = 'tf')

    print("--------------------------------------------------\nfinished!")       

if __name__ == "__main__":
    main()