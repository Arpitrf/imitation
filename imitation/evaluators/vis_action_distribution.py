import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm
import torch


class VisActionDistribution:

    def __init__(self, eval_config, trainer, *args, **kwargs):
        self.config = eval_config
        self.trainer = trainer

        self.prefix = os.path.basename(self.trainer.data_config.data[0]).split('.')[0]

    def evaluate(self, policy):
        all = {'x': [], 'y': [], 'output': []}

        print("\nEvaluating action distribution...")
        data_loader_iter = iter(self.trainer.train_loader)
        for batch in tqdm(data_loader_iter):
            output = policy.get_output(batch['obs'])

            # batch = policy.normalizer.normalize(batch)
            all['x'].append(batch['obs']['x'].cpu().numpy())
            all['y'].append(batch['actions'].cpu().numpy())
            all['output'].append(output)

        all['x'] = np.concatenate(all['x'], axis=0)
        all['y'] = np.concatenate(all['y'], axis=0)
        all['output'] = np.concatenate(all['output'], axis=0)
        
        # plot y corresponding to x
        plt.figure(figsize=(10, 5))
        plt.scatter(all['x'][:, 0], all['y'][:, 0], label='y')
        plt.scatter(all['x'][:, 0], all['output'][:, 0], label='output')
        plt.ylim(np.min(all['y'][:, 0])-2, np.max(all['y'][:, 0])+2)
        plt.legend()
        plt.savefig(f'{self.prefix}_{self.trainer.model.__class__.__name__}.png')
        plt.close()

class VisGradDistribution:

    def __init__(self, eval_config, trainer, *args, **kwargs):
        self.config = eval_config
        self.trainer = trainer

        self.prefix = os.path.basename(self.trainer.data_config.data[0]).split('.')[0]
        
    def evaluate(self, policy):
        colors = ['C0', 'C1']

        x = torch.arange(-2, 2, 0.025, device='cuda')[:, None].float()
        y = torch.arange(-2, 2, 0.025, device='cuda')[:, None].float()
        
        y_size = y.shape[0]
        y = y.repeat(x.shape[0], 1).reshape(-1, 1, 1)
        x = torch.repeat_interleave(x, y_size, dim=0)

        grads = policy.compute_directional_grad({'x': x}, y)[:, 0]
        pred = (grads > 0).astype(int)

        plt.figure(figsize=(10, 10))
        color_picks = np.array(colors)[pred][:, 0].tolist()
        plt.scatter(x.cpu().numpy()[:, 0], y[:, 0].cpu().numpy(), c=color_picks)
        
        x = []
        y = []
        data_loader_iter = iter(self.trainer.train_loader)
        for batch in tqdm(data_loader_iter):
            batch['obs']['x'] = batch['obs']['x'].float().to('cuda')
            batch['obs'] = policy.nets["normalizer"].normalize(batch['obs'])
            batch['actions'] = policy.nets["normalizer"].normalize_by_key(batch['actions'].to('cuda').float(), key='actions')
            x.append(batch['obs']['x'].cpu().numpy())
            y.append(batch['actions'].cpu().numpy())
        x = np.concatenate(x, axis=0)
        y = np.concatenate(y, axis=0)
        plt.scatter(x[:, 0], y[:, 0], label='y', color='g')
        plt.savefig(f'{self.prefix}_compi_landscape.png')
        plt.close()