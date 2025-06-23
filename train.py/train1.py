#!/usr/bin/env python
# train.py – Decision-Transformer on BTC/USDT with FinRL + Optuna
# Author: <you> – 2025-06-12

import os, time, json, random, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW

# FinRL imports (requires finrl==1.5.2 / finrl-meta ≥0.4.0)
from finrl.marketdata.binance import BinanceDataDownloader
from finrl.feature_engineering import FeatureEngineer, INDICATORS  # Ensure state_dim = len(INDICATORS) + price/volume columns
from finrl.env.crypto_trading_env import CryptoEnv

# Your Decision-Transformer agent (must expose .train_step / .get_action / .save)
from dt_agent import DecisionTransformerAgent

# Hyper-parameter search
import optuna

# ------------------------
# 1.  Reproducibility helpers
# ------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ------------------------
# 2.  Data loading & preprocessing (FinRL Meta)
# ------------------------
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
    # Use .download() as per FinRL API; .download_data() would raise an AttributeError
    df_raw = downloader.download()
    df_raw.reset_index(inplace=True)

    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=INDICATORS,
        use_turbulence=False,
        user_defined_feature=False,
    )
    df_feat = fe.preprocess_data(df_raw)
    df_feat.sort_values("date", inplace=True)
    df_feat.reset_index(drop=True, inplace=True)
    return df_feat


def train_test_split(df: pd.DataFrame, split_ratio: float = 0.8):
    split_idx = int(len(df) * split_ratio)
    return df.iloc[:split_idx], df.iloc[split_idx:]

# ------------------------
# 3.  FinRL Environment factory
# ------------------------
def make_env(df: pd.DataFrame, **env_kwargs):
    """
    Build CryptoEnv using price_array and tech_array, not df.
    """
    price_array = df[["close"]].values  # price sequence
    tech_array  = df[INDICATORS].values   # technical indicators

    config = {
        "price_array": price_array,
        "tech_array": tech_array,
        "initial_amount": 1e5,
        "buy_cost_pct": 0.0003,
        "sell_cost_pct": 0.0003,
        "hmax": 5,
        "rewards": "sharpe",
        "state_space": price_array.shape[1] + tech_array.shape[1],
        "action_space": 3,
        "tech_indicator_list": INDICATORS,
    }
    config.update(env_kwargs)
    return CryptoEnv(config)

# ------------------------
# 4.  Evaluation metrics
# ------------------------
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
    df_perf = env.render()
    sharpe = df_perf["daily_sharpe"].iloc[-1]
    sortino = df_perf["daily_sortino"].iloc[-1]
    return {"episode_reward": total_reward, "sharpe": sharpe, "sortino": sortino}

# ------------------------
# 5.  Objective function for Optuna
# ------------------------
def objective(trial: optuna.Trial) -> float:
    set_seed(42)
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

    df = load_crypto_data(interval="15m")
    df_train, df_val = train_test_split(df)

    train_env = make_env(df_train)
    val_env   = make_env(df_val)
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    agent     = DecisionTransformerAgent(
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

    best_val_sharpe = -np.inf
    no_improve      = 0
    for epoch in range(hparams["epochs"]):
        buffer = []
        state, done = train_env.reset(), False
        while not done:
            action = agent.get_action(state, device=device)
            next_state, reward, done, _ = train_env.step(action)
            buffer.append((state, action, reward, next_state, done))
            state = next_state
        random.shuffle(buffer)

        loss = 0.0  # Initialize loss to avoid undefined variable
        if buffer:
            for start in range(0, len(buffer), hparams["batch_size"]):
                batch = buffer[start:start + hparams["batch_size"]]
                loss  = agent.train_step(batch, optimizer)
        # Log even if no batches processed; loss remains 0.0
        writer.add_scalar("loss/train", loss, epoch)

        val_metrics = evaluate(agent, val_env, device=device)
        writer.add_scalar("sharpe/val", val_metrics["sharpe"], epoch)
        writer.add_scalar("reward/val", val_metrics["episode_reward"], epoch)
        if val_metrics["sharpe"] > best_val_sharpe:
            best_val_sharpe = val_metrics["sharpe"]
            no_improve = 0
            torch.save(agent.state_dict(), f"best_model_trial_{trial.number}.pt")
        else:
            no_improve += 1
            if no_improve >= hparams["patience"]:
                break

    writer.close()
    return -best_val_sharpe

# ------------------------
# 6.  Entrypoint
# ------------------------
def main():
    set_seed(42)
    study = optuna.create_study(
        study_name="DT_BTCUSDT_15m", direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
        sampler=optuna.samplers.TPESampler(multivariate=True),
        storage="sqlite:///optuna_dt_btc.db", load_if_exists=True
    )
    study.optimize(objective, n_trials=25, timeout=3600)
    print("Best Sharpe:", -study.best_value)
    print("Best hyper-params:", study.best_params)

    # Final training
    best = study.best_params
    df_full = load_crypto_data(interval="15m")
    env     = make_env(df_full)
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    agent   = DecisionTransformerAgent(
        state_dim=env.state_dim, act_dim=env.action_space.n,
        context_len=best["context_len"], n_layers=best["n_layers"],
        n_heads=best["n_heads"], dropout=best["dropout"],
        gamma=best["gamma"], device=device,
        grad_steps=best.get("grad_steps", 1),
        normalize_obs=True,
        normalize_reward=True,
    )
    optimizer = AdamW(agent.parameters(), lr=best["lr"], weight_decay=0.007)
    writer    = SummaryWriter(log_dir="runs/final")
    for epoch in range(best["epochs"]):
        buffer = []
        state, done = env.reset(), False
        while not done:
            action = agent.get_action(state, device=device)
            next_state, reward, done, _ = env.step(action)
            buffer.append((state, action, reward, next_state, done))
            state = next_state
        random.shuffle(buffer)

        loss = 0.0  # Initialize loss before batch processing
        if buffer:
            for start in range(0, len(buffer), best["batch_size"]):
                batch = buffer[start:start + best["batch_size"]]
                loss  = agent.train_step(batch, optimizer)
        writer.add_scalar("loss/train", loss, epoch)
    writer.close()

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(agent.state_dict(), "checkpoints/dt_btcusdt_final.pt")
    with open("checkpoints/best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    print("Training complete – model & params saved in ./checkpoints")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
