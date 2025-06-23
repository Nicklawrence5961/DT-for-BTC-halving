# Decision Transformer for BTC Halving

This project experiments with applying a Decision Transformer agent to trade Bitcoin around halving events. Market data is downloaded through FinRL and Optuna is used for fast hyper-parameter tuning.

## Required Files

The training scripts expect a `dt_agent.py` file in the repository root. It must define a `DecisionTransformerAgent` class exposing `train_step`, `get_action`, and `save` methods. Place your implementation next to `decisiontransformer.py` and the `train.py` folder.

## Setup

1. **Create a virtual environment** using Python 3.9.13:

   ```bash
   python3.9.13 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies** from `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

   FinRL 1.5.x may require installation from GitHub:

   ```bash
   pip install git+https://github.com/AI4Finance-LLC/FinRL.git@v1.5.2
   pip install finrl-meta>=0.4.0
   ```

3. **Run training** using one of the scripts in the `train.py` directory:

   ```bash
   python train.py/train.py   # main training script
   python train.py/train1.py  # alternative script
   ```

