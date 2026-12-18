from torch.utils.data import DataLoader

from data_provider.data_loader import (
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_Custom,
    Dataset_Pred,
)
from data_provider.imts_loader import Dataset_IMTS_PhysioNet, imts_collate_fn


data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'physionet': Dataset_IMTS_PhysioNet,
}


def data_provider(args, flag, train_shuffle_flag=True):
    timeenc = 0 if args.embed != 'timeF' else 1
    train_only = getattr(args, 'train_only', False)

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
    else:
        shuffle_flag = train_shuffle_flag if flag == 'train' else False
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    if args.data == 'physionet':
        if flag == 'pred':
            raise NotImplementedError('Prediction mode is not implemented for PhysioNet IMTS dataset.')

        data_set = Dataset_IMTS_PhysioNet(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=bool(getattr(args, 'imts_scale', 1)),
            timeenc=timeenc,
            freq=freq,
            train_only=train_only,
            imts_data_format=getattr(args, 'imts_data_format', 'pt'),
            imts_train_file=getattr(args, 'imts_train_file', 'set-a_0.0.pt'),
            imts_val_file=getattr(args, 'imts_val_file', 'set-b_0.0.pt'),
            imts_test_file=getattr(args, 'imts_test_file', 'set-c_0.0.pt'),
            imts_time_unit=getattr(args, 'imts_time_unit', 'auto'),
        )

        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=imts_collate_fn,
        )
        return data_set, data_loader

    Data = data_dict[args.data]
    if flag == 'pred':
        Data = Dataset_Pred

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
    )

    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last,
    )
    return data_set, data_loader
