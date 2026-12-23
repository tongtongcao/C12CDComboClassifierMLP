import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import pytorch_lightning as pl
import pandas as pd
import numpy as np
import time
import argparse
import os
import json
from pathlib import Path

from trainer import *
from data import *
from plotter import Plotter

"""
Parse command-line arguments for training and inference.

Returns
-------
argparse.Namespace
    Parsed command-line arguments.
"""
def parse_args():
    parser = argparse.ArgumentParser(description="MLP Training and Inference")

    parser.add_argument("--device", type=str, choices=["cpu", "gpu", "auto"], default="auto", help="Choose device: cpu, gpu, or auto (default: auto)")
    parser.add_argument("inputs", type=str, nargs="*", default=["realFakeCrossCombos.csv"], help="One or more input CSV files")
    parser.add_argument("--max_epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for DataLoader")
    parser.add_argument("--outdir", type=str, default="outputs/local", help="Directory to save models and plots")
    parser.add_argument("--end_name", type=str, default="", help="Optional suffix to append to output files (default: none)")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for optimizer")
    parser.add_argument("--dropout", type=float, default=0, help="Dropout rate for the MLP model (default: 0.1)")
    parser.add_argument("--no_train", action="store_true", help="Skip training and only run inference using a saved model")
    parser.add_argument("--enable_progress_bar", action="store_true", help="Enable progress bar during training (default: disabled)")
    parser.add_argument("--model_file", type=str, default=None, help="Path to TorchScript model (.pt). If omitted, use the default model.")
    parser.add_argument("--norm_file", type=str, default=None, help="Path to normalization statistics (norm_stats.json). If omitted, use the default normalization.")
    return parser.parse_args()


class TrackDataset(Dataset):
    def __init__(self, features, labels, normalize=True, stats=None):
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.normalize = normalize
        self.input_dim = self.features.shape[1]

        # Normalization statistics
        if stats is None:
            self.stats = {}
            for i in range(self.input_dim):
                self.stats[f"in_mean_{i}"] = 0.0
                self.stats[f"in_std_{i}"] = 1.0
        else:
            self.stats = stats

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx].copy()
        y = self.labels[idx].copy()

        if self.normalize:
            for layer in range(9):
                if layer < 3:
                    start = layer * 5
                    # Six endpoint coordinates
                    for j in range(4):
                        i = start + j
                        x[i] = (x[i] - self.stats[f"in_mean_{i}"]) / self.stats[f"in_std_{i}"]

                    # Mask
                    mask_index = start + 4

                    if x[mask_index] == 0:
                        x[start:start + 4] = 0.0
                else:
                    start = 3*5 + (layer-3) * 4
                    # Six endpoint coordinates
                    for j in range(3):
                        i = start + j
                        x[i] = (x[i] - self.stats[f"in_mean_{i}"]) / self.stats[f"in_std_{i}"]

                    # Mask
                    mask_index = start + 3

                    if x[mask_index] == 0:
                        x[start:start + 3] = 0.0

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y,dtype=torch.float32)
        )


def main():

    args = parse_args()

    outDir = args.outdir
    maxEpochs = args.max_epochs
    batchSize = args.batch_size
    end_name = args.end_name

    doTraining = not args.no_train

    os.makedirs(
        outDir,
        exist_ok=True
    )

    # Load data
    print("\n\nLoading data...")

    startT_data = time.time()

    features_all = []
    labels_all = []

    for fname in args.inputs:
        print(f"Loading data from {fname} ...")
        features, labels = read_data(fname)
        features_all.append(features)
        labels_all.append(labels)

    # Concatenate all files
    features_all = np.concatenate(features_all, axis=0).astype(np.float32)
    labels_all = np.concatenate(labels_all,axis=0).astype(np.float32)
    feature_dim = features_all.shape[1]

    # Check dimensions
    print(f"\nLoaded {len(labels_all)} samples")
    print(f"Feature dimension: {feature_dim}")
    print(f"Number of classes: 2")
    print(f"Positive samples: {np.sum(labels_all == 1)}")
    print(f"Negative samples: {np.sum(labels_all == 0)}")

    # Train / validation split
    train_size = int(0.8 * len(features_all))
    val_size = (len(features_all) - train_size)

    indices = np.random.RandomState(42).permutation(len(features_all))

    train_idx = indices[:train_size]
    val_idx = indices[train_size:]

    train_features = features_all[train_idx]
    train_labels = labels_all[train_idx]

    val_features = features_all[val_idx]
    val_labels = labels_all[val_idx]

    # Calculate pos_weight using training samples only
    train_labels = labels_all[train_idx]
    num_pos = (train_labels == 1).sum().item()
    num_neg = (train_labels == 0).sum().item()
    if num_pos == 0:
        raise ValueError("No positive samples in training set.")
    pos_weight = num_neg / num_pos

    # Paths
    feature_stats_path_out = os.path.join(outDir, f"feature_stats_{end_name}.json")
    BASE_DIR = Path(__file__).resolve().parent
    NETS_DIR = BASE_DIR / "nets"

    # Load or compute normalization statistics
    if args.no_train:
        feature_stats_path = (
            Path(args.norm_file).expanduser().resolve()
            if args.norm_file is not None
            else NETS_DIR / "feature_stats_default.json"
        )
        print(f"Loading normalization stats from: {feature_stats_path}")

        if not feature_stats_path.exists():
            raise FileNotFoundError(f"Normalization stats not found: {feature_stats_path}")
        with open(feature_stats_path,"r") as f:
            norm_stats = json.load(f)
        print("Loaded normalization statistics.")
    else:
        print("\n=== Computing normalization statistics ===")
        norm_stats = {}

        # ======================================================
        # Input feature statistics
        # Only samples with mask == 1 are used for calculating
        # coordinate mean/std.
        # ======================================================
        for layer in range(9):
            if layer < 3:
                start = layer * 5
                mask_index = start + 4

                # Select valid measurements
                valid_mask = (train_features[:, mask_index] == 1)
                n_valid = np.sum(valid_mask)
                print(f"Layer {layer + 1:2d}: {n_valid} valid / {len(train_features)} total ({100.0 * n_valid / len(train_features):.2f}%)")

                # Calculate statistics for six endpoint coordinates using ONLY valid measurements.
                for j in range(3):
                    i = start + j
                    valid_values = train_features[valid_mask,i]
                    if len(valid_values) == 0:
                        raise ValueError(f"Layer {layer + 1}, feature {j}: no valid measurements found.")
                    mean = valid_values.mean()
                    std = valid_values.std()

                    # Protect against zero standard deviation
                    if std < 1.0e-8:
                        std = 1.0

                    norm_stats[f"in_mean_{i}"] = float(mean)
                    norm_stats[f"in_std_{i}"] = float(std)

                # Layer normalization
                norm_stats[f"in_mean_{start + 3}"] = 5.0
                norm_stats[f"in_std_{start + 3}"] = 8.0
            else:
                start = 3*5 + (layer-3) * 4
                mask_index = start + 3

                # Select valid measurements
                valid_mask = (train_features[:, mask_index] == 1)
                n_valid = np.sum(valid_mask)
                print(
                    f"Layer {layer + 1:2d}: {n_valid} valid / {len(train_features)} total ({100.0 * n_valid / len(train_features):.2f}%)")

                # Calculate statistics for six endpoint coordinates using ONLY valid measurements.
                for j in range(2):
                    i = start + j
                    valid_values = train_features[valid_mask, i]
                    if len(valid_values) == 0:
                        raise ValueError(f"Layer {layer + 1}, feature {j}: no valid measurements found.")
                    mean = valid_values.mean()
                    std = valid_values.std()

                    # Protect against zero standard deviation
                    if std < 1.0e-8:
                        std = 1.0

                    norm_stats[f"in_mean_{i}"] = float(mean)
                    norm_stats[f"in_std_{i}"] = float(std)

                # Layer normalization
                norm_stats[f"in_mean_{start + 2}"] = 5.0
                norm_stats[f"in_std_{start + 2}"] = 8.0

            # Mask itself is NOT normalized
            norm_stats[f"in_mean_{mask_index}"] = 0.0
            norm_stats[f"in_std_{mask_index}"] = 1.0

        # Save normalization statistics
        with open(feature_stats_path_out, "w") as f:
            json.dump(norm_stats, f, indent=2)

        print("\nSaved normalization stats to:")
        print(feature_stats_path_out)
        print("=========================================\n")

    # Dataset
    train_set = TrackDataset(train_features, train_labels, normalize=True, stats=norm_stats)
    val_set = TrackDataset(val_features, val_labels, normalize=True, stats=norm_stats)

    print(f"\nTrain size: {train_size}")
    print(f"Validation size: {val_size}")

    # DataLoaders
    train_loader = DataLoader(train_set, batch_size=batchSize, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batchSize, shuffle=False)

    # Check sample
    x_cont, targets = next(iter(train_loader))

    print("x_cont shape:", x_cont.shape)
    print("target shape:", targets.shape)

    endT_data = time.time()

    print(f"\nLoading data took {endT_data - startT_data:.2f} s\n")

    # Plotter
    plotter = Plotter(print_dir=outDir, end_name=end_name)

    # Model
    model = comboClassifierMLP(
        input_dim=feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        lr=args.lr,
        dropout=args.dropout,
        pos_weight=pos_weight
    )

    # Loss tracker
    loss_tracker = LossTracker()

    # Training
    if doTraining:
        # Device selection
        if args.device == "cpu":
            accelerator, devices = "cpu", 1
        elif args.device == "gpu":
            if torch.cuda.is_available():
                accelerator, devices = "gpu", 1
            else:
                print("GPU requested but not available. Falling back to CPU.")
                accelerator, devices = "cpu", 1
        elif args.device == "auto":
            if torch.cuda.is_available():
                accelerator, devices = "gpu", "auto"
            else:
                accelerator, devices = "cpu", 1
        else:
            raise ValueError(f"Unknown device option: {args.device}")
        print(f"Using accelerator={accelerator}, devices={devices}")

        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            strategy="auto",
            max_epochs=maxEpochs,
            enable_progress_bar=(args.enable_progress_bar),
            log_every_n_steps=100,
            enable_checkpointing=False,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=0,
            gradient_clip_val=1.0,
            logger=False,
            callbacks=[loss_tracker]
        )

        print("\n\nTraining...")

        startT_train = time.time()

        trainer.fit(model, train_loader, val_loader)

        endT_train = time.time()

        print(f"Training took {(endT_train - startT_train) / 60:.2f} minutes\n\n")

        # Plot training loss
        plotter.plotTrainLoss(loss_tracker)

        # Save TorchScript model
        model.to("cpu")
        scripted_model = torch.jit.script(model)
        model_path = (f"{outDir}/combo_classifier_mlp_{end_name}.pt")
        scripted_model.save(model_path)
        print(f"Saved model to: {model_path}")

    # Load model
    if doTraining:
        model_file = (Path(outDir) / f"combo_classifier_mlp_{end_name}.pt")
    else:
        model_file = (
            Path(args.model_file).expanduser().resolve()
            if args.model_file is not None
            else NETS_DIR / "combo_classifier_mlp_default.pt"
        )

    model_file = model_file.resolve()

    print( "Loading model from:", model_file)

    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    model = torch.jit.load(model_file)
    model.eval()

    # Inference
    print("\nRunning inference...")

    startT_test = time.time()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for features, labels in val_loader:
            # Model already applies sigmoid in forward().
            probs = model(features)

            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

    all_probs = torch.cat(all_probs, dim=0).view(-1)
    all_labels = torch.cat(all_labels, dim=0).view(-1)

    endT_test = time.time()

    print(f"\nInference with {val_size} samples took {endT_test - startT_test:.2f} s\n")
    print(f"Predictions shape: {all_probs.shape}, Targets shape: {all_labels.shape}")

    # Plot results
    plotter.plotLabelProbs(all_probs, all_labels)
    plotter.plotTPR_TNR_vs_Threshold(all_probs, all_labels)
    plotter.plotPrecisionRecallF1_vs_Threshold(all_probs, all_labels)

    # Print sample predictions
    for i in range(min(10, all_probs.size(0))):
        print(f"Combo {i}: Prob={all_probs[i]:.3f}, Target={all_labels[i].item()}")

if __name__ == "__main__":
    main()