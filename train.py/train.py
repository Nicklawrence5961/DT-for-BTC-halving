#!/usr/bin/env python
# train.py – Decision‑Transformer on BTC/USDT with FinRL + Optuna
# Author: <you> – 2025‑06‑12

import os, time, json, random, warnings, math
from datetime import datetime, timedelta
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW

# FinRL imports (requires finrl==1.5.2 / finrl-meta ≥0.4.0)
from finrl.marketdata.binance import BinanceDataDownloader
from finrl.feature_engineering import FeatureEngineer, INDICATORS
from finrl.env.crypto_trading_env import CryptoEnv

# Your Decision‑Transformer agent (must expose .train_step / .get_action / .save)
from dt_agent import DecisionTransformerAgent        # <-- assumes dt_agent.py in same folder

# Hyper‑parameter search
import optuna

# ----------------------------------------------------------------------------------
# 1.  Reproducibility helpers
# ----------------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ----------------------------------------------------------------------------------
# 2.  Data loading & preprocessing (FinRL Meta)
# ----------------------------------------------------------------------------------
def load_crypto_data(
    start: str = "2017-01-01",
    end: str = datetime.utcnow().strftime("%Y-%m-%d"),
    interval: str = "15m",
) -> pd.DataFrame:
    """
    Fetch BTC/USDT candles from Binance and engineer features with FinRL.
    """
    downloader = BinanceDataDownloader(
        data_source="binance",
        start_date=start,
        end_date=end,
        symbol="BTCUSDT",
        interval=interval,
    )
    df_raw = downloader.download_data()
    df_raw.reset_index(inplace=True)         # FinRL expects an index‑free DataFrame

    # ----- Feature engineering -----
    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=INDICATORS,      # OHLCV + 50‑ish indicators
        use_turbulence=False,
        user_defined_feature=False,
    )
    df_feat = fe.preprocess_data(df_raw)

    # Ensure chronological order
    df_feat.sort_values("date", inplace=True)
    df_feat.reset_index(drop=True, inplace=True)
    return df_feat


def train_test_split(df: pd.DataFrame, split_ratio: float = 0.8):
    split_idx = int(len(df) * split_ratio)
    return df.iloc[:split_idx], df.iloc[split_idx:]


# ----------------------------------------------------------------------------------
# 3.  FinRL Environment factory
# ----------------------------------------------------------------------------------
def make_env(df: pd.DataFrame, **env_kwargs):
    """
    Helper that builds a CryptoEnv for one asset (BTC/USDT) with FinRL defaults.
    """
    config = {
        "df": df,
        "initial_amount": 1e5,
        "buy_cost_pct": 0.0003,
        "sell_cost_pct": 0.0003,
        "hmax": 5,                       # Max 5 units per trade → ~1–4 trades/hour
        "rewards": "sharpe",
        "state_space": df.shape[1],
        "action_space": 3,               # [0=Hold, 1=Buy, 2=Sell]
        "tech_indicator_list": INDICATORS,
    }
    config.update(env_kwargs)
    return CryptoEnv(config)


# ----------------------------------------------------------------------------------
# 4.  Evaluation metrics
# ----------------------------------------------------------------------------------
def evaluate(agent, env, device="cpu", max_steps=None):
    state, done = env.reset(), False
    total_reward, step = 0.0, 0
    while not done:
        action = agent.get_action(state, device=device, deterministic=True)
        state, reward, done, _ = env.step(action)
        total_reward += reward
        step += 1
        if max_steps and step >= max_steps:
            break
    df_perf = env.render()               # FinRL CryptoEnv returns a performance DataFrame
    sharpe = df_perf["daily_sharpe"].iloc[-1]
    sortino = df_perf["daily_sortino"].iloc[-1]
    return {"episode_reward": total_reward, "sharpe": sharpe, "sortino": sortino}


# ----------------------------------------------------------------------------------
# 5.  Objective function for Optuna
# ----------------------------------------------------------------------------------
def objective(trial: optuna.Trial) -> float:
    set_seed(42)

    # ----- Hyper‑parameter search space -----
    hparams = {
        "context_len": 24,
        "batch_size": 32,
        "lr": trial.suggest_loguniform("lr", 1e-5, 5e-4),
        "gamma": 0.99,
        "n_layers": trial.suggest_int("n_layers", 2, 6),
        "n_heads": 5,
        "dropout": 0.15,
        "epochs": 1,
        "patience": 12,
        "grad_steps": 3,
    }

    # ----- Data -----
    df = load_crypto_data(interval="15m")
    df_train, df_val = train_test_split(df)

    train_env = make_env(df_train)
    val_env   = make_env(df_val)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent  = DecisionTransformerAgent(
        state_dim=train_env.state_dim,
        act_dim=train_env.action_space.n,
        context_len=hparams["context_len"],
        n_layers=hparams["n_layers"],
        n_heads=hparams["n_heads"],
        dropout=hparams["dropout"],
        gamma=hparams["gamma"],
        device=device,
        grad_steps=hparams["grad_steps"],
        normalize_obs=True,
        normalize_reward=True,
    )

    optimizer = AdamW(agent.parameters(), lr=hparams["lr"], weight_decay=0.007)
    writer    = SummaryWriter(log_dir=f"runs/optuna_trial_{trial.number}")

    # ----- Training Loop with early stopping -----
    best_val_sharpe = -np.inf
    epochs_no_imp   = 0

    for epoch in range(hparams["epochs"]):
        # 1) gather trajectories
        state = train_env.reset()
        done  = False
        buffer = []
        while not done:
            action = agent.get_action(state, device=device)
            next_state, reward, done, _ = train_env.step(action)
            buffer.append((state, action, reward, next_state, done))
            state = next_state

        # 2) sample mini‑batches & update network
        random.shuffle(buffer)
        for start in range(0, len(buffer), hparams["batch_size"]):
            batch = buffer[start : start + hparams["batch_size"]]
            loss  = agent.train_step(batch, optimizer)
        writer.add_scalar("loss/train", loss, epoch)

        # 3) periodic validation
        if epoch % 1 == 0:
            val_metrics = evaluate(agent, val_env, device=device)
            writer.add_scalar("sharpe/val",   val_metrics["sharpe"],   epoch)
            writer.add_scalar("reward/val",   val_metrics["episode_reward"], epoch)
            # Early‑stopping check
            if val_metrics["sharpe"] > best_val_sharpe:
                best_val_sharpe = val_metrics["sharpe"]
                epochs_no_imp = 0
                # checkpoint
                torch.save(agent.state_dict(), f"best_model_trial_{trial.number}.pt")
            else:
                epochs_no_imp += 1
                if epochs_no_imp >= hparams["patience"]:
                    break   # early stop

    writer.flush()
    writer.close()

    # Optuna maximises by default → return negative Sharpe to minimise
    return -best_val_sharpe


# ----------------------------------------------------------------------------------
# 6.  Entrypoint
# ----------------------------------------------------------------------------------
def main():
    set_seed(42)

    # Allow Optuna to reuse pruned trials across restarts
    study = optuna.create_study(
        study_name="DT_BTCUSDT_15m",
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
        sampler=optuna.samplers.TPESampler(multivariate=True),
        storage="sqlite:///optuna_dt_btc.db",
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=25, timeout=60*60)   # ~1 h on laptop

    print("Best Sharpe:", -study.best_value)
    print("Best hyper‑params:", study.best_params)

    # ---- Final training on full data with best params ----
    best_params = study.best_params
    df_full = load_crypto_data(interval="15m")
    env     = make_env(df_full)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent  = DecisionTransformerAgent(
        state_dim=env.state_dim,
        act_dim=env.action_space.n,
        context_len=best_params["context_len"],
        n_layers=best_params["n_layers"],
        n_heads=best_params["n_heads"],
        dropout=best_params["dropout"],
        gamma=best_params["gamma"],
        device=device,
        grad_steps=best_params.get("grad_steps", 1),
        normalize_obs=True,
        normalize_reward=True,
    )
    optimizer = AdamW(agent.parameters(), lr=best_params["lr"], weight_decay=0.007)
    num_epochs = best_params["epochs"]

    writer = SummaryWriter(log_dir="runs/final")
    for epoch in range(num_epochs):
        state, done = env.reset(), False
        buffer = []
        while not done:
            action = agent.get_action(state, device=device)
            next_state, reward, done, _ = env.step(action)
            buffer.append((state, action, reward, next_state, done))
            state = next_state
        random.shuffle(buffer)
        for start in range(0, len(buffer), best_params["batch_size"]):
            batch = buffer[start : start + best_params["batch_size"]]
            loss  = agent.train_step(batch, optimizer)
        writer.add_scalar("loss/train", loss, epoch)
    writer.close()

    # Save artefacts
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(agent.state_dict(), "checkpoints/dt_btcusdt_final.pt")
    with open("checkpoints/best_params.json", "w") as fp:
        json.dump(best_params, fp, indent=2)
    print("Training complete – model & params saved in ./checkpoints")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
