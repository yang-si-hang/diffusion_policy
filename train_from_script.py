import sys
import hydra
from omegaconf import OmegaConf, DictConfig
from hydra.core.hydra_config import HydraConfig
import pathlib
from datetime import datetime
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.const import DP_ROOT_DIR

# 使用行缓冲，确保日志及时输出
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

# 允许在yaml文件中使用 ${eval:''} 执行任意python代码
OmegaConf.register_new_resolver("eval", eval, replace=True)

# ==================== 原来的函数入口 (保留) ====================
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'diffusion_policy','config'))
)
def main_hydra(cfg: OmegaConf):
    """
    这是原始的、通过命令行启动的函数入口。
    你可以通过 `python train.py --config-name=train_diffusion_lowdim_workspace` 来运行。
    """
    train_workspace(cfg)


# ==================== 核心训练逻辑 ====================
def train_workspace(cfg: DictConfig):
    """
    将核心的训练逻辑从 main 函数中分离出来。
    """
    # 立即解析配置，以便所有 ${now:} 解析器都使用相同的时间
    OmegaConf.resolve(cfg)

    # 如果通过 Hydra 命令行启动，可以获取输出目录
    # 如果是直接运行，HydraConfig 不会被初始化，需要手动处理或忽略
    try:
        output_dir = HydraConfig.get().runtime.output_dir
        print(f"✅ Hydra output directory: {output_dir}")
    except Exception as e:
        print(f"Hydra output directory not available (may be running directly): {e}")

    # 动态获取工作区类并实例化
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

# ==================== 运行入口 ====================
if __name__ == "__main__":
    # 使用 Hydra 的 Compose API 来加载和组合配置
    config_dir = pathlib.Path(__file__).parent
    
    # hydra.initialize 的 config_path 需要是相对于调用文件的相对路径
    # 这里我们使用绝对路径，并通过 `version_base=None` 来兼容新版hydra
    with hydra.initialize_config_dir(
        config_dir=str(config_dir.absolute()),
        version_base=None
        ):
        # `config_name` 对应你要加载的主配置文件 (例如 'train_diffusion_lowdim_workspace.yaml')
        config_name = "state_needlepick_diffusion_policy_cnn"

        #    `overrides` 是一个列表，用来覆盖或添加配置项，
        #    其格式与在命令行中指定的完全相同。
        #    例如： 'training.num_epochs=500', 'task.name=push_t_image'
        overrides = [
            # +表示在配置组中添加一个新选项
            # 例如，如果你有不同的任务配置 `pusht_image.yaml`, `block_push_image.yaml`
            # 你可以在这里切换它们。
            "training.seed=42", 
            "training.device=cuda:0",
            "training.num_epochs=2000",
            "task.dataset.max_train_episodes=500",
            "task.env_runner.n_train=10",
            "task.env_runner.n_test=50",
            "task.env_runner.n_envs=15",
        ]

        # 3. 使用 hydra.compose API 加载配置
        print("=============== Composing Hydra Config ===============")
        print(f"Config Name: {config_name}")
        print(f"Overrides: {overrides}")
        print("======================================================")
        
        cfg = hydra.compose(
            config_name=config_name,
            overrides=overrides
        )

        OmegaConf.set_struct(cfg, False)
        try:
            task_name = cfg.task.name
        except Exception as e:
            print(f"错误：无法从配置中获取 'task.name'。请检查你的 overrides 或 YAML 文件。")
            sys.exit(1) # 获取不到 task_name 则无法继续，退出程序
        
        now = datetime.now()
        date_str = now.strftime('%Y.%m.%d') # 格式: 年.月.日
        time_str = now.strftime('%H.%M.%S') # 格式: 时.分.秒
        
        # 构建最终的输出目录路径
        output_dir = pathlib.Path(DP_ROOT_DIR, 'data', 'outputs', task_name, date_str, time_str)
        output_dir.mkdir(parents=True, exist_ok=True) # 确保目录存在, compose 不会自动建目录
        
        OmegaConf.update(cfg, "output_dir", str(output_dir.absolute()))
        OmegaConf.update(cfg, "hydra.run.dir", str(output_dir.absolute()))
        OmegaConf.set_struct(cfg, True)

        # 打印最终配置（可选）
        # print(OmegaConf.to_yaml(cfg))

        train_workspace(cfg)