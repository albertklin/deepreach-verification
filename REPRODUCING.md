# Reproducing Neural Reachable Tube Networks

Instructions for training the DeepReach networks from:
**"Verification of Neural Reachable Tubes via Scenario Optimization and Conformal Prediction"** (Lin & Bansal, L4DC 2024, [arXiv:2312.08604](https://arxiv.org/abs/2312.08604))

## Overview

The paper uses two types of networks per problem:
1. **V model** (value function): Trained via DeepReach's HJI variational inequality loss to approximate the reachable tube.
2. **J model** (outlier-adjusted): A post-hoc fine-tuned version of the V model using cost-supervised trajectory data, which recovers larger verified safe volumes.

Both are `SingleBVPNet` networks: **3 hidden layers x 512 neurons, sinusoidal activation**.

## Setup

### Requirements

- Python 3.8+ (tested on 3.13)
- PyTorch with CUDA (tested on PyTorch 2.9 / CUDA 13)
- GPU with >= 8GB VRAM

### Install Dependencies

```bash
pip install torch configargparse wandb tensorboard scipy scikit-learn matplotlib tqdm plotly mpl_axes_aligner
```

### wandb

Training logs to Weights & Biases. Either log in (`wandb login`) or set `WANDB_MODE=offline` to skip.

## Problems

| Problem | Dynamics Class | State Dim | Set Mode | Description |
|---|---|---|---|---|
| Multi-Vehicle Collision | `MultiVehicleCollision` | 9 (3 Dubins cars) | avoid | 3 vehicles, collision radius 0.25, velocity 0.6 |
| Rocket Landing | `RocketLanding` | 6 (x, y, θ, vx, vy, ω) | reach | Landing zone target, gravity 9.81 |
| Rocket Landing + No-Go Zones | `ReachAvoidRocketLanding` | 6 | reach-avoid | Same dynamics with restricted zones |

## Stage 1: Train V Models (DeepReach Value Function)

These are the main neural reachable tube networks.

### Multi-Vehicle Collision Avoidance (9D)

```bash
python run_experiment.py --mode train \
  --experiment_name multivehicle \
  --wandb_project my_project --wandb_group training --wandb_name multivehicle \
  --experiment_class VerifyDeepReach \
  --dynamics_class MultiVehicleCollision \
  --num_epochs 100000 --lr 2e-5 \
  --num_hl 3 --num_nl 512 --model sine --model_mode mlp \
  --minWith target --dirichlet_loss_divisor 0.023 \
  --numpoints 65000 --num_src_samples 10000 \
  --counter_start 0 --counter_end 100000 \
  --epochs_til_CSL 10000000 \
  --batch_size 32 \
  --epochs_til_ckpt 1000 --steps_til_summary 100
```

Checkpoint saved to: `runs/multivehicle/training/checkpoints/model_epoch_100000.pth`

### Rocket Landing (6D)

```bash
python run_experiment.py --mode train \
  --experiment_name rocketlanding \
  --wandb_project my_project --wandb_group training --wandb_name rocketlanding \
  --experiment_class VerifyDeepReach \
  --dynamics_class RocketLanding \
  --num_epochs 100000 --lr 2e-5 \
  --num_hl 3 --num_nl 512 --model sine --model_mode mlp \
  --minWith target --dirichlet_loss_divisor 0.01153846153 \
  --numpoints 65000 --num_src_samples 20000 --num_target_samples 10000 \
  --counter_start 0 --counter_end 100000 \
  --epochs_til_CSL 1000000 \
  --batch_size 32 \
  --epochs_til_ckpt 1000 --steps_til_summary 100
```

Checkpoint saved to: `runs/rocketlanding/training/checkpoints/model_epoch_100000.pth`

### Rocket Landing with No-Go Zones (6D, Reach-Avoid)

```bash
python run_experiment.py --mode train \
  --experiment_name reachavoidrocketlanding \
  --wandb_project my_project --wandb_group training --wandb_name reachavoidrocketlanding \
  --experiment_class VerifyDeepReach \
  --dynamics_class ReachAvoidRocketLanding \
  --num_epochs 100000 --lr 2e-5 \
  --num_hl 3 --num_nl 512 --model sine --model_mode mlp \
  --minWith target --dirichlet_loss_divisor 0.01153846153 \
  --numpoints 65000 --num_src_samples 20000 --num_target_samples 10000 \
  --counter_start 0 --counter_end 100000 \
  --epochs_til_CSL 1000000000 \
  --batch_size 32 \
  --epochs_til_ckpt 1000 --steps_til_summary 100
```

Checkpoint saved to: `runs/reachavoidrocketlanding/training/checkpoints/model_epoch_100000.pth`

### Expected Training Time

~8 hours per model on an RTX 3090-class GPU. ~25 hours total for all three (sequential, single GPU).

## Stage 2: Train J Models (Outlier-Adjusted)

The J model fine-tunes the V model using trajectory rollout costs, downweighting conservative errors to recover larger verified safe volumes. This is the "outlier-adjusted" method from the paper.

Requires a trained V model checkpoint from Stage 1.

### Multi-Vehicle Collision

```bash
python run_J_training.py \
  --wandb_project my_project --wandb_group J_training --wandb_name multivehicle_J \
  --ckpt_path runs/multivehicle/training/checkpoints/model_epoch_100000.pth \
  --save_dir runs/multivehicle/J_training \
  --dynamics_class MultiVehicleCollision \
  --num_train_points 1000000 --num_val_points 100000 \
  --num_epochs 1000 --batch_size 1000 --lr 1e-9 \
  --conservative_error_weight 1.0 \
  --t 1.0 --dt 0.0025 --epochs_til_ckpt 5
```

### Rocket Landing

```bash
python run_J_training.py \
  --wandb_project my_project --wandb_group J_training --wandb_name rocketlanding_J \
  --ckpt_path runs/rocketlanding/training/checkpoints/model_epoch_100000.pth \
  --save_dir runs/rocketlanding/J_training \
  --dynamics_class RocketLanding \
  --num_train_points 1000000 --num_val_points 100000 \
  --num_epochs 1000 --batch_size 1000 --lr 1e-9 \
  --conservative_error_weight 0.001 \
  --t 1.0 --dt 0.0025 --epochs_til_ckpt 5
```

### Rocket Landing with No-Go Zones

```bash
python run_J_training.py \
  --wandb_project my_project --wandb_group J_training --wandb_name reachavoidrocketlanding_J \
  --ckpt_path runs/reachavoidrocketlanding/training/checkpoints/model_epoch_100000.pth \
  --save_dir runs/reachavoidrocketlanding/J_training \
  --dynamics_class ReachAvoidRocketLanding \
  --num_train_points 1000000 --num_val_points 100000 \
  --num_epochs 1000 --batch_size 1000 --lr 1e-9 \
  --conservative_error_weight 0.001 \
  --t 1.0 --dt 0.0025 --epochs_til_ckpt 5
```

Best models saved to: `runs/<experiment>/J_training/J_model_best_val_level_recovered_BRT_frac.pth`

### Expected Training Time

~1 hour per model (dominated by the initial trajectory sample generation).

## Network Architecture Details

All networks use the `SingleBVPNet` class from `utils/modules.py`.

### Loading a Trained Model

```python
from dynamics import dynamics
from utils import modules

# Create dynamics
dyn = dynamics.MultiVehicleCollision()  # or RocketLanding(), ReachAvoidRocketLanding()

# Create model
model = modules.SingleBVPNet(
    in_features=dyn.input_dim,
    out_features=1,
    type='sine',
    mode='mlp',
    final_layer_factor=1.,
    hidden_features=512,
    num_hidden_layers=3,
)

# Load checkpoint (handles both formats)
import torch
ckpt = torch.load('path/to/checkpoint.pth')
if isinstance(ckpt, dict) and 'model' in ckpt:
    model.load_state_dict(ckpt['model'])
else:
    model.load_state_dict(ckpt)
model.cuda()
model.eval()

# Evaluate: convert real coordinates to model input, run model, convert output to real value
import torch
state = torch.tensor([[0.0, 0.0, 0.5, -0.3, 0.1, 0.2, 0.0, 1.0, -0.5]])  # example 9D state
time = torch.tensor([[0.5]])  # time in [0, tMax]
coord = torch.cat([time, state], dim=-1)

with torch.no_grad():
    model_input = dyn.coord_to_input(coord.cuda())
    result = model({'coords': model_input})
    value = dyn.io_to_value(result['model_in'], result['model_out'].squeeze(dim=-1))
    print(f"Value: {value.item()}")  # negative = inside unsafe/safe set (depending on set_mode)
```

## Key Files

| File | Purpose |
|---|---|
| `run_experiment.py` | V model training entry point |
| `run_J_training.py` | J model training (outlier-adjusted) |
| `experiments/experiments.py` | `VerifyDeepReach` experiment class (training loop) |
| `dynamics/dynamics.py` | All dynamics classes with coordinate transforms |
| `utils/modules.py` | `SingleBVPNet` network architecture |
| `utils/dataio.py` | `ReachabilityDataset` (curriculum sampling) |
| `utils/losses.py` | HJI-VI loss functions |
| `utils/error_evaluators.py` | `scenario_optimization()` for trajectory rollouts |
| `utils/diff_operators.py` | Jacobian computation |

## Notes

- **Curriculum training**: The time horizon grows linearly from `tMin` to `tMax` over `counter_end` epochs. This is controlled by `--counter_end` (defaults to `--num_epochs`).
- **`dirichlet_loss_divisor`**: Reweights the boundary condition loss relative to the PDE loss. Values differ by problem (0.023 for multi-vehicle, ~0.0115 for rocket landing).
- **`epochs_til_CSL`**: Set very high to disable cost-supervised learning phases. For CSL-enabled runs (Table 1 in paper), use `--epochs_til_CSL 10000 --CSL_loss_weight 1000 --CSL_loss_frac_cutoff 0.01`.
- **Validation plots**: BRT slices are saved to checkpoints directory and logged to wandb every `epochs_til_ckpt` epochs.
- **Reproducibility**: Results may vary slightly across GPU architectures and PyTorch versions due to floating-point non-determinism, but should be qualitatively equivalent.
