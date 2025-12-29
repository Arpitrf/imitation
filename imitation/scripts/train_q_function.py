"""
Training script for Q-function using Monte Carlo returns from rollout data.
"""
import os
from tqdm import tqdm
import torch
import numpy as np
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from imitation.utils.general_utils import AttrDict
from imitation.utils.obs_utils import process_obs_dict
from imitation.utils.log_utils import log_value_in_dict, WandBLogger
from imitation.utils.tensor_utils import recursive_dict_list_tuple_apply
from imitation.utils.file_utils import get_all_obs_keys_from_config, get_shape_metadata_from_dataset, get_obs_key_to_modality_from_config
from importlib.machinery import SourceFileLoader

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

LOG = True
WANDB_PROJECT_NAME = 'bad2good'
WANDB_ENTITY_NAME = ''


class QFunctionTrainer:
    """
    Trainer for Q-function learning from Monte Carlo returns.
    """

    def __init__(self, config_path, exp_name):
        self.config_path = config_path
        self.exp_name = exp_name
        self.load_config(config_path)
        
        self.create_log()
        self.setup_data()
        self.setup_model()

    def train(self, n_epochs):
        """Main training loop."""
        self.model.train()
        
        for epoch in range(n_epochs):
            # Training phase
            train_metrics = self.train_epoch(epoch)
            
            # Logging
            if epoch % self.train_config.log_every_n_epochs == 0:
                log_str = f"Epoch {epoch}/{n_epochs} - Train: "
                for k, v in train_metrics.items():
                    log_str += f"{k}: {v:.4f} "
                print(log_str)
                
                if self.logger is not None:
                    for k, v in train_metrics.items():
                        self.logger.log_scalar(v, f"train/{k}", epoch, "train")
            
            # Validation
            if self.train_config.val_every_n_epochs > 0 and epoch % self.train_config.val_every_n_epochs == 0:
                val_metrics = self.validate(epoch)
                
                log_str = f"Epoch {epoch}/{n_epochs} - Val: "
                for k, v in val_metrics.items():
                    log_str += f"{k}: {v:.4f} "
                print(log_str)
                
                if self.logger is not None:
                    for k, v in val_metrics.items():
                        self.logger.log_scalar(v, f"val/{k}", epoch, "val")
            
            # Save checkpoint
            if epoch % self.train_config.save_every_n_epochs == 0:
                self.save_checkpoint(epoch)
            
            # Learning rate scheduling
            for scheduler in self.lr_schedulers:
                scheduler.step()

    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_mse = 0.0
        total_mae = 0.0
        num_batches = 0
        
        all_preds = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = self.move_batch_to_device(batch)

            # Forward pass
            losses = self.model.compute_loss(batch)
            
            # Backward pass
            loss = losses.total
            for optimizer in self.optimizers:
                optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (optional)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            for optimizer in self.optimizers:
                optimizer.step()
            
            # Collect metrics
            with torch.no_grad():
                q_values = self.model.forward(batch)
                returns = batch['returns']
                
                mse = torch.mean((q_values - returns) ** 2)
                mae = torch.mean(torch.abs(q_values - returns))
                
                total_loss += loss.item()
                total_mse += mse.item()
                total_mae += mae.item()
                num_batches += 1
                
                all_preds.append(q_values.cpu().numpy())
                all_targets.append(returns.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'mse': f"{mse.item():.4f}",
            })
            
            self.model.post_step_update()
        
        # Compute aggregate metrics
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        # Correlation
        correlation, _ = pearsonr(all_preds, all_targets)
        
        # R² score
        r2 = r2_score(all_targets, all_preds)
        
        metrics = {
            'loss': total_loss / num_batches,
            'mse': total_mse / num_batches,
            'mae': total_mae / num_batches,
            'correlation': correlation,
            'r2': r2,
        }
        
        return metrics

    def validate(self, epoch):
        """Validate on validation set."""
        self.model.eval()
        
        total_loss = 0.0
        total_mse = 0.0
        total_mae = 0.0
        num_batches = 0
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc=f"Validation {epoch}"):
                batch = self.move_batch_to_device(batch)
                
                losses = self.model.compute_loss(batch)
                q_values = self.model.forward(batch)
                returns = batch['returns']
                
                loss = losses.total
                mse = torch.mean((q_values - returns) ** 2)
                mae = torch.mean(torch.abs(q_values - returns))
                
                total_loss += loss.item()
                total_mse += mse.item()
                total_mae += mae.item()
                num_batches += 1
                
                all_preds.append(q_values.cpu().numpy())
                all_targets.append(returns.cpu().numpy())
        
        # Compute aggregate metrics
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        # Correlation
        correlation, _ = pearsonr(all_preds, all_targets)
        
        # R² score
        r2 = r2_score(all_targets, all_preds)
        
        # Quantile metrics
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        quantile_errors = {}
        for q in quantiles:
            pred_q = np.quantile(all_preds, q)
            target_q = np.quantile(all_targets, q)
            quantile_errors[f'quantile_{q:.2f}_error'] = abs(pred_q - target_q)
        
        metrics = {
            'loss': total_loss / num_batches,
            'mse': total_mse / num_batches,
            'mae': total_mae / num_batches,
            'correlation': correlation,
            'r2': r2,
            **quantile_errors,
        }
        
        self.model.train()
        return metrics

    def move_batch_to_device(self, batch):
        """Move batch to device."""
        def to_device(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device)
            elif isinstance(x, np.ndarray):
                return torch.from_numpy(x).float().to(self.device)
            elif isinstance(x, dict):
                return {k: to_device(v) for k, v in x.items()}
            else:
                return x
        
        return {k: to_device(v) for k, v in batch.items()}

    def create_log(self):
        """Create logging directory and logger."""
        self.log_path = os.path.join(self.train_config.output_dir, self.exp_name)
        os.makedirs(self.log_path, exist_ok=True)
        
        if LOG:
            self.logger = WandBLogger(self.exp_name, WANDB_PROJECT_NAME, WANDB_ENTITY_NAME, self.log_path, self.conf)
        else:
            self.logger = None

    def save_checkpoint(self, epoch):
        """Save model checkpoint."""
        print(f"Saving checkpoint at epoch {epoch}...")
        self.model.save_weights(epoch, self.log_path)

    def load_config(self, config_path):
        """Load configuration."""
        self.conf = SourceFileLoader('conf', config_path).load_module().config
        
        self.train_config = self.conf.train_config
        self.data_config = self.conf.data_config
        self.policy_config = self.conf.policy_config
        self.observation_config = self.conf.observation_config

        self.obs_keys = get_all_obs_keys_from_config(self.observation_config)
        self.obs_key_to_modality = get_obs_key_to_modality_from_config(self.observation_config)
        self.shape_meta = get_shape_metadata_from_dataset(
            self.data_config.data[0], 
            all_obs_keys=self.obs_keys, 
            obs_key_to_modality=self.obs_key_to_modality
        )
        
        self.evaluator_config = self.conf.evaluator_config if 'evaluator_config' in self.conf else None

    def setup_data(self):
        """Setup datasets and dataloaders."""
        self.train_dataset = self.data_config.dataset_class(
            data_paths=self.data_config.data,
            obs_keys_to_modality=self.obs_key_to_modality,
            obs_keys_to_normalize=self.observation_config.obs_keys_to_normalize,
            split='train',
            **self.data_config.dataset_kwargs
        )
        self.normalization_stats = self.train_dataset.get_normalization_stats()

        if self.train_config.val_every_n_epochs > 0:
            self.val_dataset = self.data_config.dataset_class(
                data_paths=self.data_config.data,
                obs_keys_to_modality=self.obs_key_to_modality,
                obs_keys_to_normalize=self.observation_config.obs_keys_to_normalize,
                split='val',
                **self.data_config.dataset_kwargs
            )
            
        self.setup_dataloader()
    
    def setup_dataloader(self):
        """Setup dataloaders."""
        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=self.train_config.batch_size,
            shuffle=True,
            num_workers=self.data_config.num_workers,
            pin_memory=True if DEVICE == 'cuda' else False,
        )
        
        if self.train_config.val_every_n_epochs > 0:
            self.val_loader = DataLoader(
                self.val_dataset, 
                batch_size=self.train_config.batch_size,
                shuffle=False,
                num_workers=self.data_config.num_workers,
                pin_memory=True if DEVICE == 'cuda' else False,
            )

    def setup_model(self):
        """Setup model, optimizer, and scheduler."""
        model_config = AttrDict(
            policy_config=self.policy_config,
            observation_config=self.observation_config,
            keys_to_shapes=self.shape_meta,
            keys_to_modality=self.obs_key_to_modality,
            normalization_stats=self.normalization_stats
        )
        self.model = self.policy_config.policy_class(model_config)
        self.model.to(DEVICE)
        self.model.train()
        
        self.device = DEVICE

        self.optimizers, self.lr_schedulers = self.model.get_optimizers_and_schedulers(
            num_epochs=self.train_config.num_epochs,
            epoch_every_n_steps=self.train_config.epoch_every_n_steps,
            lr=self.train_config.lr,
            weight_decay=self.train_config.weight_decay,
            scheduler=self.train_config.scheduler,
            num_warmup_steps=self.train_config.num_warmup_steps,
        )
        assert len(self.optimizers) == len(self.lr_schedulers), 'Number of optimizers and learning rate schedulers should be same'


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="path to the config file")
    parser.add_argument("--exp_name", type=str, help="unique name of the current run")
    args = parser.parse_args()

    trainer = QFunctionTrainer(config_path=args.config, exp_name=args.exp_name)
    print("Trainer created. Starting training...")
    trainer.train(n_epochs=trainer.train_config.num_epochs)

