"""
A script to run training using Hydra's Compose API.
"""
import hydra
from omegaconf import OmegaConf
from diffusion_policy.const import DP_ROOT_DIR
from train import run_task 

def main():
    output_dir = 'data/outputs/2025.10.04/22.09.45_train_diffusion_unet_lowdim_needlepick_diffusion_lowdim'

    # 使用 Hydra Compose API
    # hydra.initialize() 的作用类似于 @hydra.main 中的 config_path
    # 它会初始化Hydra，并设置配置文件的搜索路径
    # 这里的路径是相对于当前工作目录的，或者也可以使用绝对路径
    with hydra.initialize(
        version_base=None, 
        config_path=str("./")
    ):
        # hydra.compose() 的作用是加载并组合配置
        # config_name 对应你的主配置文件名 (例如 "config.yaml")
        # overrides 是一个列表，里面的字符串和你从命令行传入的参数格式完全一样
        cfg = hydra.compose(
            config_name="state_needlepick_diffusion_policy_cnn", 
            overrides=[
                "training.seed=42", 
                "training.device=cuda:0",
                # "logging.name='2025.10.04-22.09.45_train_diffusion_unet_lowdim_pusht_lowdim'",
                # # "hydra.run.dir='data/outputs/${now:%Y.%m.%d}/${now:%H.%M.%S}_${name}_${task_name}'"
                # f"hydra.run.dir={output_dir}",
                # f"output_dir={output_dir}"
            ]
        )

        # 此时，cfg 就是一个OmegaConf对象，包含了所有合并和覆盖后的配置
        # 你可以检查一下
        print("--- Composed Config from Script ---")
        # print(OmegaConf.to_yaml(cfg))

        # 现在，直接用这个配置对象调用你的核心逻辑函数
        run_task(cfg)

if __name__ == "__main__":
    main()