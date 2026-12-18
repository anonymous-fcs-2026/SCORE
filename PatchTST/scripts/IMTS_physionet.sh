#!/usr/bin/env bash

# Usage:
#   bash ./scripts/IMTS_physionet.sh 0
#   bash ./scripts/IMTS_physionet.sh 1
#   bash ./scripts/IMTS_physionet.sh 2
#   bash ./scripts/IMTS_physionet.sh 3
#   bash ./scripts/IMTS_physionet.sh 4
#   bash ./scripts/IMTS_physionet.sh 5
#   bash ./scripts/IMTS_physionet.sh 6
#   bash ./scripts/IMTS_physionet.sh 7
#   bash ./scripts/IMTS_physionet.sh 8
#
# Mode meaning:
#   0 -> Point-only baseline
#   1 -> Point + curvature-aware reconstruction
#   2 -> Point + curvature + intra-patch dynamics
#   3 -> Full hierarchical loss without hard structure masks
#   4 -> Full hierarchical loss + M_var only
#   5 -> Full hierarchical loss + M_ref only
#   6 -> Full model: ODE curvature adaptive patching + M_var + M_ref
#   7 -> Fast point-only MSE loss, MSE/MAE evaluation
#   8 -> Innovation 1+2 only: curvature adaptive patching + M_var + M_ref, point loss only

gpu_id=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES="${gpu_id}"

mode=${1:-3}

model_name=PatchTST
root_path_name="../datasets/physionet"
data_path_name="processed"

# Dataset / feature setup
enc_in=41
dec_in=41
c_out=41
seq_len=96
label_len=48
pred_len=96

# Model setup
d_model=256
n_heads=8
e_layers=2
d_ff=512
dropout=0.1

# Training setup
batch_size=16
train_epochs=30
patience=10
learning_rate=0.00005
grad_clip=1.0
imts_scale=1
point_loss=mse
eval_test_each_epoch=0
val_interval=1
progress_bar=1
save_log=1
log_dir="./logs"
log_interval=20
use_amp=0
report_paper_metrics=1
paper_metric_scale=minmax

# IMTS / ODE / adaptive patch setup
ode_hidden_dim=128
ode_solver=dopri5
min_obs_per_patch=3
min_patch_span=0.1
max_patch_span=2.0
max_patch_num=32
adaptive_patch_num=32
curvature_temperature=0.5
curvature_clip=50.0
curvature_topk_ratio=0.2
tau=0.4
dynamic_routing=1
routing_prototypes=8
routing_temperature=1.0
skip_ode=0
skip_adaptive_patching=0

# Hard structure mask setup
use_structure_masks=1
var_group_spec=""
var_isolation_layers=1
refine_mask_mode=none
coarse_quantile=0.5
fine_quantile=0.7
fast_patch_tokens=1
fast_var_tokens=1

# New 1.3 loss setup
huber_delta=1.0
lambda_obs_curv=0.5
lambda_imp=0.05

# Default staged schedule
stage_intra_epoch=5
stage_inter_epoch=10

# Loss defaults, will be overwritten by mode switch below
loss_mode=imts_hier
point_lambda=1.0
curv_lambda=0.3
intra_patch_lambda=0.2
inter_patch_lambda=0.1
model_id=physionet_imts_full_v13_1
des=mode3_full_v13_1

if [ "$mode" = "0" ]; then
    # Pure point-wise baseline
    loss_mode=mse
    point_lambda=1.0
    curv_lambda=0.0
    intra_patch_lambda=0.0
    inter_patch_lambda=0.0
    lambda_imp=0.0
    stage_intra_epoch=999
    stage_inter_epoch=999
    use_structure_masks=0
    refine_mask_mode=none
    model_id=physionet_imts_point_v13
    des=mode0_point_v13
elif [ "$mode" = "1" ]; then
    # Point-wise + curvature-aware loss
    loss_mode=imts_hier
    point_lambda=1.0
    curv_lambda=0.3
    intra_patch_lambda=0.0
    inter_patch_lambda=0.0
    lambda_imp=0.05
    stage_intra_epoch=999
    stage_inter_epoch=999
    use_structure_masks=0
    refine_mask_mode=none
    model_id=physionet_imts_curv_v13_1
    des=mode1_curv_v13_1
elif [ "$mode" = "2" ]; then
    # Point-wise + curvature + intra-patch dynamics
    loss_mode=imts_hier
    point_lambda=1.0
    curv_lambda=0.3
    intra_patch_lambda=0.2
    inter_patch_lambda=0.0
    lambda_imp=0.05
    stage_intra_epoch=5
    stage_inter_epoch=999
    use_structure_masks=0
    refine_mask_mode=none
    model_id=physionet_imts_curv_intra_v13_1
    des=mode2_curv_intra_v13_1
elif [ "$mode" = "3" ]; then
    # Full hierarchical loss without hard structure masks
    loss_mode=imts_hier
    point_lambda=1.0
    curv_lambda=0.3
    intra_patch_lambda=0.2
    inter_patch_lambda=0.1
    lambda_imp=0.05
    stage_intra_epoch=5
    stage_inter_epoch=10
    use_structure_masks=0
    refine_mask_mode=none
    model_id=physionet_imts_full_v13_1
    des=mode3_full_v13_1
elif [ "$mode" = "4" ]; then
    # Full hierarchical loss + variable hard isolation mask M_var
    loss_mode=imts_hier
    point_lambda=1.0
    curv_lambda=0.3
    intra_patch_lambda=0.2
    inter_patch_lambda=0.1
    lambda_imp=0.05
    stage_intra_epoch=5
    stage_inter_epoch=10
    use_structure_masks=1
    var_isolation_layers=1
    refine_mask_mode=none
    model_id=physionet_imts_mvar_v14
    des=mode4_mvar_v14
elif [ "$mode" = "5" ]; then
    # Full hierarchical loss + unidirectional refinement mask M_ref
    loss_mode=imts_hier
    point_lambda=1.0
    curv_lambda=0.3
    intra_patch_lambda=0.2
    inter_patch_lambda=0.1
    lambda_imp=0.05
    stage_intra_epoch=5
    stage_inter_epoch=10
    use_structure_masks=0
    refine_mask_mode=coarse_to_fine
    model_id=physionet_imts_mref_v14
    des=mode5_mref_v14
elif [ "$mode" = "6" ]; then
    # Full proposed model: ODE curvature adaptive patching + M_var + M_ref
    loss_mode=imts_hier
    point_lambda=1.0
    curv_lambda=0.3
    intra_patch_lambda=0.2
    inter_patch_lambda=0.1
    lambda_imp=0.05
    stage_intra_epoch=5
    stage_inter_epoch=10
    use_structure_masks=1
    var_isolation_layers=1
    refine_mask_mode=coarse_to_fine
    model_id=physionet_imts_struct_full_v14
    des=mode6_struct_full_v14
elif [ "$mode" = "7" ]; then
    # Fast point-only run: train with masked MSE and report MSE/MAE.
    loss_mode=imts_point
    ode_solver=fast_euler
    skip_ode=1
    skip_adaptive_patching=1
    batch_size=32
    use_amp=1
    point_lambda=1.0
    curv_lambda=0.0
    intra_patch_lambda=0.0
    inter_patch_lambda=0.0
    lambda_imp=0.0
    lambda_obs_curv=0.0
    stage_intra_epoch=999
    stage_inter_epoch=999
    use_structure_masks=0
    var_isolation_layers=0
    refine_mask_mode=none
    model_id=physionet_imts_fast_point_v14
    des=mode7_fast_point_mse_v14
elif [ "$mode" = "8" ]; then
    # Innovation 1+2 only: ODE curvature adaptive patching + M_var + M_ref, no hierarchical losses.
    loss_mode=imts_point
    point_loss=mse
    ode_solver=fast_euler
    skip_ode=0
    skip_adaptive_patching=0
    d_model=192
    d_ff=384
    ode_hidden_dim=96
    batch_size=32
    learning_rate=0.00005
    grad_clip=0.5
    max_patch_num=16
    adaptive_patch_num=16
    coarse_quantile=0.3
    fine_quantile=0.85
    var_group_spec=""
    val_interval=2
    use_amp=0
    point_lambda=1.0
    curv_lambda=0.0
    intra_patch_lambda=0.0
    inter_patch_lambda=0.0
    lambda_imp=0.0
    lambda_obs_curv=0.0
    stage_intra_epoch=999
    stage_inter_epoch=999
    use_structure_masks=1
    dynamic_routing=1
    var_isolation_layers=1
    refine_mask_mode=coarse_to_fine
    fast_patch_tokens=1
    fast_var_tokens=1
    model_id=physionet_imts_struct_point_v15
    des=mode8_struct_point_mse_v15
else
    echo "Invalid mode: $mode"
    echo "Use one of: 0, 1, 2, 3, 4, 5, 6, 7, 8"
    exit 1
fi

echo "Running PhysioNet experiment with mode=$mode"
echo "model_id=$model_id"
echo "loss_mode=$loss_mode"
echo "point_lambda=$point_lambda curv_lambda=$curv_lambda intra_patch_lambda=$intra_patch_lambda inter_patch_lambda=$inter_patch_lambda lambda_imp=$lambda_imp"
echo "stage_intra_epoch=$stage_intra_epoch stage_inter_epoch=$stage_inter_epoch lambda_obs_curv=$lambda_obs_curv huber_delta=$huber_delta"
echo "use_structure_masks=$use_structure_masks var_isolation_layers=$var_isolation_layers refine_mask_mode=$refine_mask_mode fast_patch_tokens=$fast_patch_tokens fast_var_tokens=$fast_var_tokens"
echo "var_group_spec=${var_group_spec:-<per-variable>} coarse_quantile=$coarse_quantile fine_quantile=$fine_quantile"
echo "skip_ode=$skip_ode skip_adaptive_patching=$skip_adaptive_patching imts_scale=$imts_scale point_loss=$point_loss"
echo "progress_bar=$progress_bar save_log=$save_log log_dir=$log_dir val_interval=$val_interval use_amp=$use_amp grad_clip=$grad_clip"
echo "paper_metric_scale=$paper_metric_scale report_paper_metrics=$report_paper_metrics table=MSEx1e-3/MAEx1e-2"

amp_arg=""
if [ "$use_amp" = "1" ]; then
    amp_arg="--use_amp"
fi

python -u run_longExp.py \
  --is_training 1 \
  --model_id $model_id \
  --model $model_name \
  --data physionet \
  --root_path $root_path_name \
  --data_path $data_path_name \
  --imts_train_file set-a_0.0.pt \
  --imts_val_file set-b_0.0.pt \
  --imts_test_file set-c_0.0.pt \
  --imts_scale $imts_scale \
  --use_imts 1 \
  --loss_mode $loss_mode \
  --point_loss $point_loss \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --enc_in $enc_in \
  --dec_in $dec_in \
  --c_out $c_out \
  --d_model $d_model \
  --n_heads $n_heads \
  --e_layers $e_layers \
  --d_ff $d_ff \
  --dropout $dropout \
  --batch_size $batch_size \
  --train_epochs $train_epochs \
  --patience $patience \
  --learning_rate $learning_rate \
  --grad_clip $grad_clip \
  $amp_arg \
  --ode_hidden_dim $ode_hidden_dim \
  --ode_solver $ode_solver \
  --min_obs_per_patch $min_obs_per_patch \
  --min_patch_span $min_patch_span \
  --max_patch_span $max_patch_span \
  --max_patch_num $max_patch_num \
  --adaptive_patch_num $adaptive_patch_num \
  --curvature_temperature $curvature_temperature \
  --curvature_clip $curvature_clip \
  --curvature_topk_ratio $curvature_topk_ratio \
  --tau $tau \
  --dynamic_routing $dynamic_routing \
  --routing_prototypes $routing_prototypes \
  --routing_temperature $routing_temperature \
  --skip_ode $skip_ode \
  --skip_adaptive_patching $skip_adaptive_patching \
  --fast_patch_tokens $fast_patch_tokens \
  --use_structure_masks $use_structure_masks \
  --var_group_spec "$var_group_spec" \
  --var_isolation_layers $var_isolation_layers \
  --refine_mask_mode $refine_mask_mode \
  --coarse_quantile $coarse_quantile \
  --fine_quantile $fine_quantile \
  --fast_var_tokens $fast_var_tokens \
  --point_lambda $point_lambda \
  --curv_lambda $curv_lambda \
  --intra_patch_lambda $intra_patch_lambda \
  --inter_patch_lambda $inter_patch_lambda \
  --lambda_imp $lambda_imp \
  --lambda_obs_curv $lambda_obs_curv \
  --huber_delta $huber_delta \
  --stage_intra_epoch $stage_intra_epoch \
  --stage_inter_epoch $stage_inter_epoch \
  --itr 1 \
  --num_workers 0 \
  --eval_test_each_epoch $eval_test_each_epoch \
  --val_interval $val_interval \
  --progress_bar $progress_bar \
  --save_log $save_log \
  --log_dir $log_dir \
  --log_interval $log_interval \
  --report_paper_metrics $report_paper_metrics \
  --paper_metric_scale $paper_metric_scale \
  --gpu $gpu_id \
  --des $des
