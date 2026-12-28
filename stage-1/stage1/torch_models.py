"""CUDA-first sequence adapters for the Stage 1 tensor contract."""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn


class RecurrentForecaster(nn.Module):
    def __init__(self, input_size: int, kind: str, hidden_size: int = 64,
                 layers: int = 2, dropout: float = 0.1, outputs: int = 7):
        super().__init__()
        cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.encoder = cls(input_size, hidden_size, num_layers=layers,
                           dropout=dropout if layers > 1 else 0.0,
                           batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, outputs))

    def forward(self, x):
        encoded, _ = self.encoder(x)
        return self.head(encoded[:, -1])


class StockTFTAdapter(nn.Module):
    """Wrap PyTorch Forecasting's TFT with the Stage 1 fixed-window interface."""
    def __init__(self, network, dataset_parameters: dict, feature_names: list[str],
                 target_feature_index: int, target_mean: float, target_scale: float,
                 selected_horizon: int | None):
        super().__init__()
        self.network = network
        self.dataset_parameters = dataset_parameters
        self.feature_names = list(feature_names)
        self.target_feature_index = int(target_feature_index)
        self.target_mean = float(target_mean)
        self.target_scale = float(target_scale)
        self.selected_horizon = selected_horizon
        self.model_class = "pytorch_forecasting.TemporalFusionTransformer"

    def predict_windows(self, x: np.ndarray, *, device="cuda", batch_size=256) -> np.ndarray:
        from pytorch_forecasting import TimeSeriesDataSet

        data = _tft_frame(x, None, self.feature_names, self.target_feature_index,
                          self.target_mean, self.target_scale)
        dataset = TimeSeriesDataSet.from_parameters(
            self.dataset_parameters, data, predict=True, stop_randomization=True)
        loader = dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
        self.network.to(torch.device(device)).eval()
        predictions = []
        with torch.no_grad():
            for batch_x, _ in loader:
                batch_x = {key: value.to(device) if torch.is_tensor(value) else value
                           for key, value in batch_x.items()}
                result = self.network(batch_x)["prediction"]
                predictions.append(result.squeeze(-1).detach().cpu().numpy())
        result = np.concatenate(predictions, axis=0) if predictions else np.empty((0, 7), dtype=np.float32)
        if self.selected_horizon is not None:
            return result[:, self.selected_horizon:self.selected_horizon + 1]
        return result


def _tft_frame(x: np.ndarray, y: np.ndarray | None, feature_names: list[str],
               target_feature_index: int, target_mean: float, target_scale: float):
    """Make one isolated 28+7 sequence per sample; decoder covariates stay unknown."""
    import pandas as pd

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 28 or x.shape[2] != len(feature_names):
        raise ValueError("Stock TFT expects (samples, 28, ordered_features) windows")
    if not 0 <= target_feature_index < x.shape[2]:
        raise ValueError("TFT target feature index is outside the input feature list")
    if y is not None and (y.ndim != 2 or y.shape != (len(x), 7)):
        raise ValueError("Stock TFT target must have shape (samples, 7)")

    total = len(x) * 35
    data = {name: np.zeros(total, dtype=np.float32) for name in feature_names}
    target = np.zeros(total, dtype=np.float32)
    time_idx = np.tile(np.arange(35, dtype=np.int64), len(x))
    series = np.repeat(np.arange(len(x), dtype=np.int64), 35)
    for i in range(len(x)):
        offset = i * 35
        enc = slice(offset, offset + 28)
        dec = slice(offset + 28, offset + 35)
        for j, name in enumerate(feature_names):
            data[name][enc] = x[i, :, j]
        target[enc] = x[i, :, target_feature_index] * target_scale + target_mean
        if y is not None:
            target[dec] = y[i]
    frame = pd.DataFrame(data)
    frame["target"] = target
    frame["time_idx"] = time_idx
    frame["series_id"] = series
    return frame


def _fit_stock_tft(x_train, y_train, x_valid, y_valid, *, seed, device,
                   feature_names, target_feature_index, target_mean, target_scale,
                   hidden_size, layers, dropout, heads, epochs, patience,
                   batch_size, learning_rate, optimizer_name, selected_horizon):
    import pytorch_forecasting
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import TorchNormalizer
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    from pytorch_forecasting.metrics import MAE

    train_frame = _tft_frame(x_train, y_train, feature_names, target_feature_index,
                             target_mean, target_scale)
    valid_frame = _tft_frame(x_valid, y_valid, feature_names, target_feature_index,
                             target_mean, target_scale)
    training = TimeSeriesDataSet(
        train_frame,
        time_idx="time_idx",
        target="target",
        group_ids=["series_id"],
        categorical_encoders={"series_id": NaNLabelEncoder(add_nan=True)},
        min_encoder_length=28,
        max_encoder_length=28,
        min_prediction_length=7,
        max_prediction_length=7,
        time_varying_unknown_reals=["target", *feature_names],
        time_varying_known_reals=[],
        target_normalizer=TorchNormalizer(method="identity", center=False),
        add_relative_time_idx=True,
        add_target_scales=False,
        add_encoder_length=False,
        allow_missing_timesteps=False,
    )
    validation = TimeSeriesDataSet.from_dataset(
        training, valid_frame, predict=True, stop_randomization=True)
    train_loader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    valid_loader = validation.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    model = TemporalFusionTransformer.from_dataset(
        training,
        hidden_size=hidden_size,
        hidden_continuous_size=hidden_size,
        attention_head_size=heads,
        lstm_layers=layers,
        dropout=dropout,
        output_size=1,
        loss=MAE(),
        learning_rate=learning_rate,
        optimizer=optimizer_name,
        log_interval=-1,
        log_val_interval=-1,
        reduce_on_plateau_patience=max(1, patience // 2),
    )
    dev = torch.device(device)
    model.to(dev)
    if optimizer_name.lower() != "adam":
        raise ValueError(f"Unsupported TFT optimizer: {optimizer_name}")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    started = time.perf_counter()
    best_validation_mae = float("inf")
    best_state = None
    stale = 0
    epochs_ran = 0
    model.train()
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = {key: value.to(dev) if torch.is_tensor(value) else value
                       for key, value in batch_x.items()}
            target = batch_y[0].to(dev).float()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)["prediction"].squeeze(-1)
            if selected_horizon is None:
                loss = torch.nn.functional.l1_loss(prediction, target)
            else:
                loss = torch.nn.functional.l1_loss(prediction[:, selected_horizon], target[:, selected_horizon])
            loss.backward()
            optimizer.step()
        model.eval()
        absolute_sum = 0.0
        observations = 0
        with torch.no_grad():
            for batch_x, batch_y in valid_loader:
                batch_x = {key: value.to(dev) if torch.is_tensor(value) else value
                           for key, value in batch_x.items()}
                target = batch_y[0].to(dev).float()
                prediction = model(batch_x)["prediction"].squeeze(-1)
                if selected_horizon is None:
                    error = (prediction - target).abs()
                else:
                    error = (prediction[:, selected_horizon] - target[:, selected_horizon]).abs()
                absolute_sum += float(error.sum().item())
                observations += error.numel()
        if observations == 0:
            raise RuntimeError("Stock TFT validation dataset produced no target values")
        validation_mae = absolute_sum / observations
        epochs_ran = epoch + 1
        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Stock TFT training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)

    adapter = StockTFTAdapter(model, training.get_parameters(), feature_names,
                              target_feature_index, target_mean, target_scale,
                              selected_horizon)
    adapter.to(torch.device(device)).eval()
    prediction = adapter.predict_windows(x_valid, device=device, batch_size=batch_size)
    return adapter, prediction, {
        "best_internal_mae": best_validation_mae,
        "epochs_ran": epochs_ran,
        "training_seconds": time.perf_counter() - started,
        "device": str(device),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "implementation": "pytorch_forecasting.TemporalFusionTransformer",
        "loss": "MAE",
        "max_encoder_length": 28,
        "max_prediction_length": 7,
        "selected_horizon": None if selected_horizon is None else int(selected_horizon + 1),
        "pytorch_forecasting_version": pytorch_forecasting.__version__,
    }


def fit_sequence(kind: str, x_train: np.ndarray, y_train: np.ndarray,
                 x_valid: np.ndarray, y_valid: np.ndarray, *, seed=42,
                 device="cuda", hidden_size=64, layers=2, dropout=0.1,
                 heads=4, epochs=50, patience=8, batch_size=256,
                 learning_rate=1e-3, optimizer_name="adam", feature_names=None,
                 target_feature_index=0, target_mean=0.0, target_scale=1.0,
                 selected_horizon=None):
    if kind not in {"lstm", "gru", "tft"}:
        raise ValueError(f"Unsupported sequence adapter: {kind}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    dev = torch.device(device)
    outputs = 1 if y_train.ndim == 1 else y_train.shape[1]
    width = x_train.shape[-1]
    if kind == "tft":
        if y_train.ndim != 2 or y_train.shape[1] != 7:
            raise ValueError("Stock TFT requires the seven-horizon target matrix")
        if selected_horizon is not None and not 0 <= int(selected_horizon) < 7:
            raise ValueError("selected_horizon must be 0 through 6")
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(width)]
        return _fit_stock_tft(
            x_train, np.asarray(y_train, dtype=np.float32), x_valid,
            np.asarray(y_valid, dtype=np.float32), seed=seed, device=device,
            feature_names=feature_names, target_feature_index=target_feature_index,
            target_mean=target_mean, target_scale=target_scale,
            hidden_size=hidden_size, layers=layers, dropout=dropout, heads=heads,
            epochs=epochs, patience=patience, batch_size=batch_size,
            learning_rate=learning_rate, optimizer_name=optimizer_name,
            selected_horizon=selected_horizon)
    model = RecurrentForecaster(width, kind, hidden_size, layers, dropout, outputs)
    model.to(dev)
    tx = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    ty = torch.as_tensor(y_train, dtype=torch.float32, device=dev)
    vx = torch.as_tensor(x_valid, dtype=torch.float32, device=dev)
    vy = torch.as_tensor(y_valid, dtype=torch.float32, device=dev)
    if ty.ndim == 1: ty = ty.unsqueeze(-1)
    if vy.ndim == 1: vy = vy.unsqueeze(-1)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best = float("inf"); best_state = None; stale = 0; started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(tx), device=dev)
        for ix in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.l1_loss(model(tx[ix]), ty[ix])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(torch.nn.functional.l1_loss(model(vx), vy).item())
        if val < best:
            best = val; stale = 0; best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(): prediction = model(vx).detach().cpu().numpy()
    return model, prediction, {"best_internal_mae": best, "epochs_ran": epoch + 1,
                              "training_seconds": time.perf_counter() - started,
                              "device": str(dev), "parameter_count": sum(p.numel() for p in model.parameters())}


def predict_sequence(model: nn.Module, x: np.ndarray, *, device="cuda", batch_size=512) -> np.ndarray:
    if isinstance(model, StockTFTAdapter):
        return model.predict_windows(x, device=device, batch_size=batch_size)
    model.eval(); dev = torch.device(device); outputs=[]
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=dev)
            outputs.append(model(xb).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, 7), dtype=np.float32)
