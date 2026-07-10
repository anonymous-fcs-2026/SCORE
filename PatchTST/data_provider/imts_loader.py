import os
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class Dataset_IMTS_PhysioNet(Dataset):
    def __init__(
        self,
        root_path,
        flag='train',
        size=None,
        features='M',
        data_path='processed',
        target='OT',
        scale=True,
        timeenc=0,
        freq='h',
        train_only=False,
        imts_data_format='pt',
        imts_train_file='set-a_0.0.pt',
        imts_val_file='set-b_0.0.pt',
        imts_test_file='set-c_0.0.pt',
        imts_time_unit='auto',
    ):
        self.flag = flag
        self.root_path = root_path
        self.data_path = data_path
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.train_only = train_only
        self.imts_data_format = imts_data_format
        self.imts_time_unit = imts_time_unit

        if size is None:
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 96
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        if flag == 'train':
            file_name = imts_train_file
        elif flag == 'val':
            file_name = imts_train_file if train_only else imts_val_file
        elif flag == 'test':
            file_name = imts_test_file
        else:
            file_name = imts_test_file

        file_path = os.path.join(self.root_path, self.data_path, file_name)
        self.data = torch.load(file_path, map_location='cpu')
        self.scaler_mean = None
        self.scaler_std = None
        self.paper_min = None
        self.paper_max = None
        if self.scale:
            stats_path = os.path.join(self.root_path, self.data_path, imts_train_file)
            stats_data = self.data if file_path == stats_path else torch.load(stats_path, map_location='cpu')
            (
                self.scaler_mean,
                self.scaler_std,
                self.paper_min,
                self.paper_max,
            ) = self._compute_observed_stats(stats_data)

    def __len__(self):
        return len(self.data)

    def _to_tensor(self, x, dtype=torch.float32):
        if torch.is_tensor(x):
            return x.to(dtype)
        return torch.tensor(x, dtype=dtype)

    def _extract_sample_fields(self, sample):
        # 兼容 tuple/list: (record_id, time_steps, values, mask)
        if isinstance(sample, (tuple, list)) and len(sample) >= 4:
            _, tt, vals, mask = sample[:4]
        elif isinstance(sample, dict):
            tt = sample['time_steps']
            vals = sample['values']
            mask = sample['mask']
        else:
            raise ValueError('Unsupported PhysioNet sample format.')
        return tt, vals, mask

    def _compute_observed_stats(self, data):
        value_sum = None
        value_sq_sum = None
        value_count = None
        value_min = None
        value_max = None

        for sample in data:
            _, vals, mask = self._extract_sample_fields(sample)
            vals = self._to_tensor(vals, dtype=torch.float32)
            mask = self._to_tensor(mask, dtype=torch.float32)

            if vals.dim() == 1:
                vals = vals.unsqueeze(-1)
            if mask.dim() == 1:
                mask = mask.unsqueeze(-1)

            mask = (mask > 0).float()
            observed_vals = vals * mask

            sample_sum = observed_vals.sum(dim=0)
            sample_sq_sum = observed_vals.pow(2).sum(dim=0)
            sample_count = mask.sum(dim=0)
            inf = torch.full_like(vals, float('inf'))
            ninf = torch.full_like(vals, float('-inf'))
            sample_min = torch.where(mask > 0, vals, inf).min(dim=0).values
            sample_max = torch.where(mask > 0, vals, ninf).max(dim=0).values

            if value_sum is None:
                value_sum = sample_sum
                value_sq_sum = sample_sq_sum
                value_count = sample_count
                value_min = sample_min
                value_max = sample_max
            else:
                value_sum = value_sum + sample_sum
                value_sq_sum = value_sq_sum + sample_sq_sum
                value_count = value_count + sample_count
                value_min = torch.minimum(value_min, sample_min)
                value_max = torch.maximum(value_max, sample_max)

        if value_sum is None:
            raise ValueError('Cannot compute IMTS scaler from an empty dataset.')

        safe_count = value_count.clamp_min(1.0)
        mean = value_sum / safe_count
        var = value_sq_sum / safe_count - mean.pow(2)
        std = torch.sqrt(var.clamp_min(1e-6))

        no_observation = value_count <= 0
        mean = torch.where(no_observation, torch.zeros_like(mean), mean)
        std = torch.where(no_observation, torch.ones_like(std), std)
        value_min = torch.where(no_observation, torch.zeros_like(value_min), value_min)
        value_max = torch.where(no_observation, torch.ones_like(value_max), value_max)
        same_value = (value_max - value_min).abs() <= 1e-6
        value_max = torch.where(same_value, value_min + 1.0, value_max)
        return mean, std, value_min, value_max

    def _scale_values(self, vals, mask):
        if not self.scale or self.scaler_mean is None or self.scaler_std is None:
            return vals
        mean = self.scaler_mean.to(vals.device, vals.dtype)
        std = self.scaler_std.to(vals.device, vals.dtype)
        scaled = (vals - mean.unsqueeze(0)) / std.unsqueeze(0)
        return scaled * (mask > 0).float()

    def inverse_transform(self, values):
        if not self.scale or self.scaler_mean is None or self.scaler_std is None:
            return values
        if torch.is_tensor(values):
            mean = self.scaler_mean.to(values.device, values.dtype)
            std = self.scaler_std.to(values.device, values.dtype)
            view_shape = [1] * (values.dim() - 1) + [-1]
            return values * std.view(*view_shape) + mean.view(*view_shape)

        mean = self.scaler_mean.cpu().numpy()
        std = self.scaler_std.cpu().numpy()
        return values * std + mean

    def paper_transform(self, values, scale='minmax'):
        if scale == 'none':
            return values

        raw_values = self.inverse_transform(values)
        if scale == 'raw':
            return raw_values

        if scale != 'minmax':
            raise ValueError('Unsupported paper metric scale: {}'.format(scale))

        if self.paper_min is None or self.paper_max is None:
            return raw_values

        if torch.is_tensor(raw_values):
            min_v = self.paper_min.to(raw_values.device, raw_values.dtype)
            max_v = self.paper_max.to(raw_values.device, raw_values.dtype)
            view_shape = [1] * (raw_values.dim() - 1) + [-1]
            denom = (max_v - min_v).clamp_min(1e-6).view(*view_shape)
            return (raw_values - min_v.view(*view_shape)) / denom

        min_v = self.paper_min.cpu().numpy()
        max_v = self.paper_max.cpu().numpy()
        return (raw_values - min_v) / (max_v - min_v + 1e-6)

    def _split_forecast_window(self, tt, vals, mask):
        total_len = vals.shape[0]
        need_len = self.seq_len + self.pred_len

        if total_len >= need_len:
            tt = tt[:need_len]
            vals = vals[:need_len]
            mask = mask[:need_len]
        else:
            pad_len = need_len - total_len
            tt_pad = torch.zeros(pad_len, dtype=tt.dtype)
            vals_pad = torch.zeros(pad_len, vals.shape[-1], dtype=vals.dtype)
            mask_pad = torch.zeros(pad_len, mask.shape[-1], dtype=mask.dtype)

            tt = torch.cat([tt, tt_pad], dim=0)
            vals = torch.cat([vals, vals_pad], dim=0)
            mask = torch.cat([mask, mask_pad], dim=0)

        seq_x = vals[:self.seq_len]
        seq_y = vals[self.seq_len - self.label_len:self.seq_len + self.pred_len]

        seq_x_time = tt[:self.seq_len]
        seq_y_time = tt[self.seq_len - self.label_len:self.seq_len + self.pred_len]

        seq_x_mask = mask[:self.seq_len]
        seq_y_mask = mask[self.seq_len - self.label_len:self.seq_len + self.pred_len]

        return seq_x, seq_y, seq_x_time, seq_y_time, seq_x_mask, seq_y_mask

    def __getitem__(self, index):
        sample = self.data[index]
        tt, vals, mask = self._extract_sample_fields(sample)

        tt = self._to_tensor(tt, dtype=torch.float32)
        vals = self._to_tensor(vals, dtype=torch.float32)
        mask = self._to_tensor(mask, dtype=torch.float32)

        if tt.dim() > 1:
            tt = tt.squeeze(-1)
        if vals.dim() == 1:
            vals = vals.unsqueeze(-1)
        if mask.dim() == 1:
            mask = mask.unsqueeze(-1)

        vals = self._scale_values(vals, mask)

        seq_x, seq_y, seq_x_time, seq_y_time, seq_x_mask, seq_y_mask = self._split_forecast_window(
            tt, vals, mask
        )

        return {
            'x': seq_x,
            'y': seq_y,
            'x_time': seq_x_time,
            'y_time': seq_y_time,
            'x_mask': seq_x_mask,
            'y_mask': seq_y_mask,
        }


def imts_collate_fn(batch):
    x = [item['x'] for item in batch]
    y = [item['y'] for item in batch]
    x_time = [item['x_time'] for item in batch]
    y_time = [item['y_time'] for item in batch]
    x_mask = [item['x_mask'] for item in batch]
    y_mask = [item['y_mask'] for item in batch]

    x_lens = torch.tensor([item.shape[0] for item in x], dtype=torch.long)
    y_lens = torch.tensor([item.shape[0] for item in y], dtype=torch.long)

    x = pad_sequence(x, batch_first=True, padding_value=0.0)
    y = pad_sequence(y, batch_first=True, padding_value=0.0)
    x_time = pad_sequence(x_time, batch_first=True, padding_value=0.0)
    y_time = pad_sequence(y_time, batch_first=True, padding_value=0.0)
    x_mask = pad_sequence(x_mask, batch_first=True, padding_value=0.0)
    y_mask = pad_sequence(y_mask, batch_first=True, padding_value=0.0)

    x_valid_mask = torch.zeros(x.size(0), x.size(1), dtype=torch.float32)
    y_valid_mask = torch.zeros(y.size(0), y.size(1), dtype=torch.float32)
    x_padding_mask = torch.ones(x.size(0), x.size(1), dtype=torch.bool)
    y_padding_mask = torch.ones(y.size(0), y.size(1), dtype=torch.bool)

    for i, l in enumerate(x_lens):
        x_valid_mask[i, :l] = 1.0
        x_padding_mask[i, :l] = False
    for i, l in enumerate(y_lens):
        y_valid_mask[i, :l] = 1.0
        y_padding_mask[i, :l] = False

    return {
        'x': x,
        'y': y,
        'x_time': x_time,
        'y_time': y_time,
        'x_mask': x_mask,
        'y_mask': y_mask,
        'x_valid_mask': x_valid_mask,
        'y_valid_mask': y_valid_mask,
        'x_padding_mask': x_padding_mask,
        'y_padding_mask': y_padding_mask,
    }
