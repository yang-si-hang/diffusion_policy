"""
copy from eval.py
支持从脚本内直接运行以便调试
Usage:
python eval.py --checkpoint data/image/pusht/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt -o data/pusht_eval_output
也可以用 -s 参数覆盖配置，例如 -s task.env_runner.n_eval_episodes=50
"""
import shutil
import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)
import numpy as np
import os
import pathlib
import click
import hydra
import torch
import dill
import wandb
import json
from omegaconf import OmegaConf
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.data_util import find_unserializable_items, NumpyJSONEncoder

# 设置为 True 来进入调试模式，设置为 False 来使用命令行模式
DEBUG_MODE = True


def run_eval_logic(checkpoint, output_dir, device, overrides=tuple()):
    """
    核心评估逻辑函数
    """
    if pathlib.Path(output_dir).exists():
        if click.confirm(f"输出路径 '{output_dir}' 已存在。是否要删除并重建该目录以清空其内容？", default=False):
            # 如果用户确认，则执行清空操作
            print(f"正在清空目录: {output_dir}")
            try:
                shutil.rmtree(output_dir)
                pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
                print("目录已成功清空并重建。")
            except Exception as e:
                click.echo(f"操作目录时发生错误: {e}", err=True)
                raise click.Abort()
        else:
            # 如果用户选择不清空，则进行二次确认，询问是否要继续
            click.confirm("好的，目录内容将保留。要继续执行吗 (这可能会覆盖现有文件) ?", abort=True)
    else:
        print(f"输出路径 '{output_dir}' 不存在，正在创建...")
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # load checkpoint
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']

    # handle overrides
    override_cfg = OmegaConf.from_dotlist(overrides)
    cfg = OmegaConf.merge(cfg, override_cfg)
    
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    
    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model
    
    device = torch.device(device)
    policy.to(device)
    policy.eval()
    
    # run eval
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=output_dir)
    runner_log = env_runner.run(policy)
    
    # dump log to json
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            json_log[key] = value
            # print(f"{key}: {value}")

    # ==================== 测试哪些变量不能被JSON序列化 ====================
    # print("\n" + "="*50)
    # print("--- Starting JSON serialization debug scan ---")
    # find_unserializable_items(json_log) # 调用扫描函数
    # print("--- Scan complete. Now attempting to save JSON. ---")
    # print("="*50 + "\n")
    # =================================================================

    out_path = os.path.join(output_dir, 'eval_log.json')
    json.dump(json_log, open(out_path, 'w'), indent=2, sort_keys=True, cls=NumpyJSONEncoder)    # 自定义的JSON编码器, 转换numpy类型
    print(f"Evaluation complete. Results saved to {out_path}")


@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', required=True)
@click.option('-d', '--device', default='cuda:0')
@click.option('-s', '--set', 'overrides', multiple=True, 
              help="Set hydra config overrides, e.g., -s task.env_runner.n_eval_episodes=50")
def main(checkpoint, output_dir, device, overrides):
    run_eval_logic(checkpoint, output_dir, device, overrides)


if __name__ == '__main__':
    if DEBUG_MODE:
        # 调试模式：手动设置所有参数，然后直接调用核心逻辑
        print("="*50)
        print("!!! RUNNING IN DEBUG MODE !!!")
        print("="*50)

        # 在这里填入你用于调试的固定参数
        debug_checkpoint_path = 'data/outputs/needlepick_diffusion_lowdim/2025.10.09/16.41.13/checkpoints/epoch=1900-test_mean_score=-0.220.ckpt'
        debug_output_dir = 'data/eval/needlepick_diffusion_lowdim/2025.10.09/16.41.13/epoch=1900-test_mean_score=-0.220'
        debug_device = 'cuda:0'
        debug_overrides = (
            "task.env_runner.n_train=0",
            "task.env_runner.n_test=50",
            "task.env_runner.n_train_vis=0",
            "task.env_runner.n_test_vis=10",
            "task.env_runner.test_start_seed=1000",
            "task.env_runner.n_obs_steps=2",
            "task.env_runner.n_action_steps=8"
        )

        # 检查调试用的checkpoint文件是否存在
        if not os.path.exists(debug_checkpoint_path):
            print(f"FATAL: Debug checkpoint file not found at: {debug_checkpoint_path}")
            print("Please update the `debug_checkpoint_path` variable in the script.")
        else:
            run_eval_logic(
                checkpoint=debug_checkpoint_path,
                output_dir=debug_output_dir,
                device=debug_device,
                overrides=debug_overrides
            )
    else:
        main()