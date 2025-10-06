"""
Usage:
Training:
python train.py --config-name=train_diffusion_lowdim_workspace
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig
import pathlib
from diffusion_policy.workspace.base_workspace import BaseWorkspace

# allows arbitrary python code execution in configs using the ${eval:''} resolver
# 用于在yaml文件中执行任意python代码
OmegaConf.register_new_resolver("eval", eval, replace=True)

# @hydra.main(
#     version_base=None,
#     config_path=str(pathlib.Path(__file__).parent.joinpath(
#         'diffusion_policy','config'))
# )
# def main(cfg: OmegaConf):
#     # resolve immediately so all the ${now:} resolvers
#     # will use the same time.
#     OmegaConf.resolve(cfg)

#     output_dir = HydraConfig.get().runtime.output_dir
#     print(f"✅ Hydra output directory: {output_dir}")

#     cls = hydra.utils.get_class(cfg._target_)
#     workspace: BaseWorkspace = cls(cfg)
#     workspace.run()


def run_task(cfg: OmegaConf):
    """
    这个函数包含了你应用的核心逻辑。
    """
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    # 注意：当以编程方式运行时，HydraConfig 不会自动设置
    # 所以我们需要检查它是否存在
    if HydraConfig.initialized():
        output_dir = HydraConfig.get().runtime.output_dir
        print(f"✅ Hydra output directory: {output_dir}")
    else:
        # 如果不是通过 @hydra.main 运行，可以自己指定输出目录或从cfg中获取
        output_dir = cfg.get("output_dir", "default_output")
        print(f"✅ Manual output directory: {output_dir}")

    # print("--- Running Main Task ---")
    # print("--- Current Configuration ---")
    # print(OmegaConf.to_yaml(cfg))

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg, output_dir=output_dir)
    workspace.run()
    print("--- Task Finished ---")


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'diffusion_policy', 'config')),
    config_name="config"  # 假设你的主配置文件是 config.yaml
)
def main_hydra_entry(cfg: OmegaConf):
    run_task(cfg)


if __name__ == "__main__":
    main_hydra_entry()