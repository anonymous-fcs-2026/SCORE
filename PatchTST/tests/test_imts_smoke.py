import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from data_provider.data_loader import Dataset_IMTS, imts_collate_fn
from models.PatchTST import Model
from utils.imts_losses import compute_losses


def _make_sample(length, future_length, channels):
    hist_times = np.cumsum(np.random.uniform(0.1, 0.5, size=length)).astype(np.float32)
    fut_times = hist_times[-1] + np.cumsum(np.random.uniform(0.1, 0.5, size=future_length)).astype(np.float32)

    hist_values = np.stack(
        [
            np.sin(hist_times + i) + 0.1 * np.cos(2.0 * hist_times + i)
            for i in range(channels)
        ],
        axis=-1,
    ).astype(np.float32)
    fut_values = np.stack(
        [
            np.sin(fut_times + i) + 0.1 * np.cos(2.0 * fut_times + i)
            for i in range(channels)
        ],
        axis=-1,
    ).astype(np.float32)

    hist_mask = (np.random.rand(length, channels) > 0.15).astype(np.float32)
    fut_mask = (np.random.rand(future_length, channels) > 0.1).astype(np.float32)

    # Ensure each timestamp has at least one valid channel.
    hist_mask[np.arange(length), np.random.randint(0, channels, size=length)] = 1.0
    fut_mask[np.arange(future_length), np.random.randint(0, channels, size=future_length)] = 1.0
    return hist_values, hist_times, hist_mask, fut_values, fut_times, fut_mask


def _build_npz(path, channels=3):
    data = {}
    for split in ['train', 'val', 'test']:
        samples = [_make_sample(7 + i, 5 + (i % 2), channels) for i in range(4)]
        data[f'{split}_hist_values'] = np.array([item[0] for item in samples], dtype=object)
        data[f'{split}_hist_times'] = np.array([item[1] for item in samples], dtype=object)
        data[f'{split}_hist_mask'] = np.array([item[2] for item in samples], dtype=object)
        data[f'{split}_fut_values'] = np.array([item[3] for item in samples], dtype=object)
        data[f'{split}_fut_times'] = np.array([item[4] for item in samples], dtype=object)
        data[f'{split}_fut_mask'] = np.array([item[5] for item in samples], dtype=object)
    np.savez(path, **data)


def main():
    torch.manual_seed(7)
    np.random.seed(7)

    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, 'imts.npz')
        _build_npz(data_path)
        dataset = Dataset_IMTS(root_path=tmpdir, data_path='imts.npz', flag='train')
        batch = imts_collate_fn([dataset[0], dataset[1]])

        args = SimpleNamespace(
            use_imts=1,
            seq_len=int(batch['hist_values'].shape[1]),
            pred_len=int(batch['fut_values'].shape[1]),
            enc_in=3,
            c_out=3,
            ode_hidden_dim=16,
            ode_solver='dopri5',
            curvature_temperature=0.5,
            curvature_clip=50.0,
            min_obs_per_patch=2,
            min_patch_span=0.1,
            max_patch_span=2.0,
            max_patch_num=8,
            d_model=32,
            n_heads=4,
            d_ff=64,
            e_layers=2,
            dropout=0.1,
            lambda_curv=1.0,
            lambda_dyn=1.0,
            lambda_rel=1.0,
            lambda_imp=0.2,
            lambda_obs_curv=0.5,
            point_lambda=1.0,
            huber_delta=1.0,
            curv_lambda=1.0,
            intra_patch_lambda=1.0,
            inter_patch_lambda=1.0,
        )

        model = Model(args)
        out = model(
            batch['hist_values'].float(),
            batch_x_time=batch['hist_times'].float(),
            batch_x_mask=batch['hist_mask'].float(),
            fut_times=batch['fut_times'].float(),
            padding_mask=batch['hist_padding_mask'].bool(),
        )

        total_loss, stats = compute_losses(
            out,
            {
                'fut_values': batch['fut_values'].float(),
                'fut_times': batch['fut_times'].float(),
                'fut_mask': batch['fut_mask'].float(),
                'fut_padding_mask': batch['fut_padding_mask'].bool(),
            },
            args,
        )

        assert out['pred'].shape == batch['fut_values'].shape
        assert out['coarse_pred'].shape == batch['fut_values'].shape
        assert out['future_importance'].shape == batch['fut_times'].shape
        assert torch.isfinite(total_loss)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        finite_grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert finite_grads and all(torch.isfinite(g).all() for g in finite_grads)
        assert any(g.abs().sum() > 0 for g in finite_grads)
        optimizer.step()
        assert out['ode_stats']['solve_calls'] == 1
        assert out['curvature'].dim() == 3
        assert torch.isfinite(out['future_latent']).all()

        for key in ['point', 'curv', 'dyn', 'rel', 'imp', 'avg_patch_num']:
            assert key in stats
            assert torch.isfinite(stats[key])

        print('smoke test passed')


def test_full_model_forward_backward_optimizer_step():
    """pytest-discoverable wrapper; main also runs this when invoked directly."""
    main()


if __name__ == '__main__':
    main()
