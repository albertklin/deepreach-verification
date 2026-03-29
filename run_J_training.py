import os
import wandb
import configargparse
import inspect
from tqdm import tqdm
import torch
import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

from utils import modules
from utils.error_evaluators import scenario_optimization, ValueThresholdValidator, SliceSampleGenerator
from dynamics import dynamics

p = configargparse.ArgumentParser()

p.add_argument('--wandb_project', type=str, required=True, help='wandb project')
p.add_argument('--wandb_group', type=str, required=True, help='wandb group')
p.add_argument('--wandb_name', type=str, required=True, help='name of wandb run')
p.add_argument('--model_type', type=str, default='sine', choices=['sine', 'relu'], help='whether to use sine or relu activations')
p.add_argument('--normalize_data', default=False, action='store_true', help='whether to normalize the datasets (used only if model_type is relu)')
p.add_argument('--learn_error', default=False, action='store_true', help='whether to learn just the error (used only if model_type is relu)')
p.add_argument('--ckpt_path', type=str, required=True, help='path to checkpoint to use as policy (and as warmstart to J model if model_type is sine)')
p.add_argument('--save_dir', type=str, required=True, help='dir to save J model')
p.add_argument('--epochs_til_ckpt', type=int, default=5, help='num epochs between ckpts')

p.add_argument('--tMin', type=float, default=0.0, help='tMin')
p.add_argument('--t', type=float, default=1.0, help='time at which to run J training')
p.add_argument('--dt', type=float, default=0.0025, help='dt used for trajectory rollout')
p.add_argument('--num_train_points', type=int, default=1000000, help='num of train points for learning J')
p.add_argument('--num_val_points', type=int, default=100000, help='num of val points for evaluating the learned J')
p.add_argument('--num_epochs', type=int, default=1000, help='num of epochs to train for')
p.add_argument('--batch_size', type=int, default=1000, help='batch size')
p.add_argument('--lr', type=float, default=1e-9, help='learning rate')
p.add_argument('--conservative_error_weight', type=float, default=1.0, help='weight of the errors that lead to conservatism (reach: pred > true, avoid: pred < true) relative to errors that lead to optimism')
p.add_argument('--ignore_outward_errors', default=False, action='store_true', help='whether to ignore outward errors (i.e. pred > true when true > 0 and pred < true when true < 0)')

# load dynamics_class choices dynamically from dynamics module
dynamics_classes_dict = {name: clss for name, clss in inspect.getmembers(dynamics, inspect.isclass) if clss.__bases__[0] == dynamics.Dynamics}
p.add_argument('--dynamics_class', type=str, required=True, choices=dynamics_classes_dict.keys(), help='Dynamics class to use.')
# load special dynamics_class arguments dynamically from chosen dynamics class
dynamics_class = dynamics_classes_dict[p.parse_known_args()[0].dynamics_class]
dynamics_params = {name: param for name, param in inspect.signature(dynamics_class).parameters.items() if name != 'self'}
for param in dynamics_params.keys():
    if dynamics_params[param].annotation is bool:
        p.add_argument('--' + param, type=dynamics_params[param].annotation, default=False, help='special dynamics_class argument')
    else:
        p.add_argument('--' + param, type=dynamics_params[param].annotation, required=True, help='special dynamics_class argument')

args = p.parse_args()
assert not args.normalize_data or args.model_type == 'relu'
assert not args.learn_error or args.model_type == 'relu'

# start wandb
wandb.init(
    project = args.wandb_project,
    group = args.wandb_group,
    name = args.wandb_name,
)
wandb.config.update(args)

# create save dir
if not os.path.exists(args.save_dir):
    os.makedirs(args.save_dir)

# create dynamics
dynamics_class = getattr(dynamics, args.dynamics_class)
dynamics = dynamics_class(**{argname: getattr(args, argname) for argname in inspect.signature(dynamics_class).parameters.keys() if argname != 'self'})

# load policy
policy = modules.SingleBVPNet(
    in_features=dynamics.input_dim, 
    out_features=1, 
    type='sine', 
    mode='mlp', 
    final_layer_factor=1., 
    hidden_features=512,
    num_hidden_layers=3,
)
try:
    policy.load_state_dict(torch.load(args.ckpt_path))
except:
    policy.load_state_dict(torch.load(args.ckpt_path)['model'])
policy.cuda()

# generate datasets
dataset = scenario_optimization(
    model=policy, policy=policy, dynamics=dynamics,
    tMin=args.tMin, tMax=args.t, dt=args.dt,
    set_type="BRT", control_type="value",
    scenario_batch_size=min(args.num_train_points, 100000), sample_batch_size=min(10*args.num_train_points, 1000000),
    sample_generator=SliceSampleGenerator(dynamics=dynamics, slices=[None]*dynamics.state_dim),
    sample_validator=ValueThresholdValidator(v_min=float('-inf'), v_max=float('inf')),
    violation_validator=ValueThresholdValidator(v_min=float('-inf'), v_max=0.0),
    max_scenarios=args.num_train_points, max_samples=1000*args.num_train_points
)
assert dataset['maxed_scenarios']
states = dataset['states']
costs = dataset['costs']
if args.model_type == 'relu' and args.learn_error:
    with torch.no_grad():
        times = torch.full((args.num_train_points, 1), args.t)
        coords = torch.cat((times, states), dim=-1)
        results = policy({'coords': dynamics.coord_to_input(coords.cuda())})
        orig_preds = dynamics.io_to_value(results['model_in'], results['model_out'].squeeze(dim=-1))
        orig_errors = (orig_preds - costs.cuda()).cpu()
if args.model_type == 'relu' and args.normalize_data:
    states_mean = torch.mean(states, dim=0)
    states_std = torch.std(states, dim=0)
    costs_mean = torch.mean(costs, dim=0)
    costs_std = torch.std(costs, dim=0)
    if args.learn_error:
        orig_errors_mean = torch.mean(orig_errors, dim=0)
        orig_errors_std = torch.std(orig_errors, dim=0)

val_dataset = scenario_optimization(
    model=policy, policy=policy, dynamics=dynamics,
    tMin=args.tMin, tMax=args.t, dt=args.dt,
    set_type="BRT", control_type="value",
    scenario_batch_size=min(args.num_val_points, 100000), sample_batch_size=min(10*args.num_val_points, 1000000),
    sample_generator=SliceSampleGenerator(dynamics=dynamics, slices=[None]*dynamics.state_dim),
    sample_validator=ValueThresholdValidator(v_min=float('-inf'), v_max=float('inf')),
    violation_validator=ValueThresholdValidator(v_min=float('-inf'), v_max=0.0),
    max_scenarios=args.num_val_points, max_samples=1000*args.num_val_points
)
assert val_dataset['maxed_scenarios']
val_states = val_dataset['states']
val_costs = val_dataset['costs']
if args.model_type == 'relu' and args.learn_error:
    with torch.no_grad():
        val_times = torch.full((args.num_val_points, 1), args.t)
        val_coords = torch.cat((val_times, val_states), dim=-1)
        val_results = policy({'coords': dynamics.coord_to_input(val_coords.cuda())})
        val_orig_preds = dynamics.io_to_value(val_results['model_in'], val_results['model_out'].squeeze(dim=-1))

# create model
if args.model_type == 'sine':
    model = policy
elif args.model_type == 'relu':
    model = modules.SingleBVPNet(
        in_features=dynamics.input_dim if not args.normalize_data else dynamics.state_dim,
        out_features=1,
        type='relu',
        mode='mlp',
        final_layer_factor=1., 
        hidden_features=512,
        num_hidden_layers=3,
    )
    policy.eval()
    policy.requires_grad_(False)
model.cuda()

# create optimizer
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

# fit model to train data
best_val_level_recovered_BRT_frac = 0 if dynamics.set_mode == 'reach' else 1
for epoch in tqdm(range(args.num_epochs)):
    model.train()
    model.requires_grad_(True)

    idxs = torch.randperm(args.num_train_points)
    for batch in range(math.ceil(args.num_train_points/args.batch_size)):
        batch_idxs = idxs[batch*args.batch_size:(batch+1)*args.batch_size]

        batch_times = torch.full((args.batch_size, 1), args.t)
        batch_states = states[batch_idxs]
        batch_coords = torch.cat((batch_times, batch_states), dim=-1)

        if args.model_type == 'relu' and args.normalize_data:
            batch_normalized_coords = batch_coords.clone()
            batch_normalized_coords[..., 1:] = (batch_coords[..., 1:] - states_mean) / states_std
            batch_results = model({'coords': batch_normalized_coords[..., 1:].cuda()})
            if args.learn_error:
                batch_preds = orig_preds[batch_idxs].cuda() - batch_results['model_out'].squeeze(dim=-1) * orig_errors_std + orig_errors_mean
            else:
                batch_preds = batch_results['model_out'].squeeze(dim=-1) * costs_std + costs_mean
        else:
            batch_results = model({'coords': dynamics.coord_to_input(batch_coords.cuda())})
            batch_preds = dynamics.io_to_value(batch_results['model_in'], batch_results['model_out'].squeeze(dim=-1))
        
        batch_costs = costs[batch_idxs].cuda()
        batch_errors = batch_preds - batch_costs
        batch_is_conservative_error = (batch_errors > 0) if dynamics.set_mode == 'reach' else (batch_errors < 0)
        batch_weights = torch.ones_like(batch_errors)
        batch_weights[batch_is_conservative_error] = args.conservative_error_weight
        if args.ignore_outward_errors:
            batch_weights[torch.logical_and(batch_costs < 0, batch_errors < 0)] = 0
            batch_weights[torch.logical_and(batch_costs > 0, batch_errors > 0)] = 0
        batch_loss = torch.mean(batch_weights*torch.pow(batch_errors, 2))
        opt.zero_grad()
        batch_loss.backward()
        opt.step()
    
    # evaluate on val_dataset
    with torch.no_grad():
        val_times = torch.full((args.num_val_points, 1), args.t)
        val_coords = torch.cat((val_times, val_states), dim=-1)

        if args.model_type == 'relu' and args.normalize_data:
            val_normalized_coords = val_coords.clone()
            val_normalized_coords[..., 1:] = (val_coords[..., 1:] - states_mean) / states_std
            val_results = model({'coords': val_normalized_coords[..., 1:].cuda()})
            if args.learn_error:
                val_preds = val_orig_preds.cuda() - val_results['model_out'].squeeze(dim=-1) * orig_errors_std + orig_errors_mean
            else:
                val_preds = val_results['model_out'].squeeze(dim=-1) * costs_std + costs_mean
        else:
            val_results = model({'coords': dynamics.coord_to_input(val_coords.cuda())})
            val_preds = dynamics.io_to_value(val_results['model_in'], val_results['model_out'].squeeze(dim=-1))
        
        val_errors = val_preds - val_costs.cuda()
        val_is_conservative_error = (val_errors > 0) if dynamics.set_mode == 'reach' else (val_errors < 0)
        val_weights = torch.ones_like(val_errors)
        val_weights[val_is_conservative_error] = args.conservative_error_weight
        if args.ignore_outward_errors:
            val_weights[torch.logical_and(val_costs.cuda() < 0, val_errors < 0)] = 0
            val_weights[torch.logical_and(val_costs.cuda() > 0, val_errors > 0)] = 0
        val_loss = torch.mean(val_weights*torch.pow(val_errors, 2)).item()
        val_num_conservative_errors = torch.sum(val_is_conservative_error).item()

    # log plots, loss, conservative error fraction, recovered BRT fraction
    val_level_recovered_BRT_frac = torch.sum(val_preds < (torch.min(val_preds[val_costs.cuda() > 0]) if dynamics.set_mode == 'reach' else torch.max(val_preds[val_costs.cuda() < 0]))).item() / args.num_val_points
    log = {
        "step": epoch+1,
        "train_batch_loss": batch_loss.item(),
        "train_batch_conservative_error_frac": torch.sum(batch_is_conservative_error).item() / args.batch_size,
        "train_batch_level_recovered_BRT_frac": torch.sum(batch_preds < (torch.min(batch_preds[batch_costs.cuda() > 0]) if dynamics.set_mode == 'reach' else torch.max(batch_preds[batch_costs.cuda() < 0]))).item() / args.batch_size,
        "val_loss": val_loss,
        "val_conservative_error_frac": val_num_conservative_errors / args.num_val_points,
        "val_level_recovered_BRT_frac": val_level_recovered_BRT_frac,
    }

    torch.save(model, os.path.join(args.save_dir, f'J_model_epoch_{epoch+1}.pth'))

    # save J model if determined best for level recovery by val
    if ((dynamics.set_mode == 'reach') and (val_level_recovered_BRT_frac > best_val_level_recovered_BRT_frac)) or ((dynamics.set_mode == 'avoid') and (val_level_recovered_BRT_frac < best_val_level_recovered_BRT_frac)):
        best_val_level_recovered_BRT_frac = val_level_recovered_BRT_frac
        torch.save(model, os.path.join(args.save_dir, f'J_model_best_val_level_recovered_BRT_frac.pth'))

    if (epoch+1)%args.epochs_til_ckpt==0:
        # produce plots
        model.eval()
        model.requires_grad_(False)

        time_resolution = 3
        x_resolution = 200
        y_resolution = 200
        z_resolution = 5
        plot_config = dynamics.plot_config()

        state_test_range = dynamics.state_test_range()
        x_min, x_max = state_test_range[plot_config['x_axis_idx']]
        y_min, y_max = state_test_range[plot_config['y_axis_idx']]
        z_min, z_max = state_test_range[plot_config['z_axis_idx']]

        times = torch.linspace(args.tMin, args.t, time_resolution)
        xs = torch.linspace(x_min, x_max, x_resolution)
        ys = torch.linspace(y_min, y_max, y_resolution)
        zs = torch.linspace(z_min, z_max, z_resolution)
        xys = torch.cartesian_prod(xs, ys)
        
        plt.close()
        fig = plt.figure(figsize=(5*len(times), 5*len(zs)))
        for i in range(len(times)):
            for j in range(len(zs)):
                coords = torch.zeros(x_resolution*y_resolution, dynamics.state_dim + 1)
                coords[:, 0] = times[i]
                coords[:, 1:] = torch.tensor(plot_config['state_slices'])
                coords[:, 1 + plot_config['x_axis_idx']] = xys[:, 0]
                coords[:, 1 + plot_config['y_axis_idx']] = xys[:, 1]
                coords[:, 1 + plot_config['z_axis_idx']] = zs[j]

                with torch.no_grad():
                    if args.model_type == 'relu' and args.normalize_data:
                        normalized_coords = coords.clone()
                        normalized_coords[..., 1:] = (coords[..., 1:] - states_mean) / states_std
                        model_results = model({'coords': normalized_coords[..., 1:].cuda()})
                        if args.learn_error:
                            policy_results = policy({'coords': dynamics.coord_to_input(coords.cuda())})
                            policy_values = dynamics.io_to_value(policy_results['model_in'].detach(), policy_results['model_out'].squeeze(dim=-1).detach())
                            values = policy_values - model_results['model_out'].squeeze(dim=-1) * orig_errors_std + orig_errors_mean
                        else:
                            values = model_results['model_out'].squeeze(dim=-1) * costs_std + costs_mean
                    else:
                        model_results = model({'coords': dynamics.coord_to_input(coords.cuda())})
                        values = dynamics.io_to_value(model_results['model_in'].detach(), model_results['model_out'].squeeze(dim=-1).detach())
                
                ax = fig.add_subplot(len(times), len(zs), (j+1) + i*len(zs))
                ax.set_title('t = %0.2f, %s = %0.2f' % (times[i], plot_config['state_labels'][plot_config['z_axis_idx']], zs[j]))
                s = ax.imshow(1*(values.detach().cpu().numpy().reshape(x_resolution, y_resolution).T <= 0), cmap='bwr', origin='lower', extent=(-1., 1., -1., 1.))
                fig.tight_layout()
                fig.colorbar(s, shrink=0.25)

        log.update({
            "J_plot": wandb.Image(fig),
        })

    wandb.log(log)