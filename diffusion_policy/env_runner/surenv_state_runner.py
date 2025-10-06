"""
copy from pusht_keypoints_runner, not implement parallel and video recording yet
"""
import wandb
import numpy as np
import gymnasium as gym
import pybullet as p
import torch
from PIL import Image
import torchvision.transforms as transforms
import collections
import pathlib
import tqdm
import dill
import math
import wandb.sdk.data_types.video as wv
import shutil

# from diffusion_policy.env.pusht.pusht_image_env import PushTImageEnv
# from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
# from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
# from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
# from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder

from diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
import sim_envs.gymnasium_utils
from diffusion_policy.gymnasium_utils.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gymnasium_utils.async_vector_env import AsyncVectorEnv


class SurenvStateRunner(BaseLowdimRunner):
    def __init__(self,
            output_dir,
            env_name,
            n_train=10,
            n_train_vis=0,
            train_start_seed=0,
            n_test=50,
            n_test_vis=0,
            test_start_seed=10000,
            max_steps=100,
            n_obs_steps=4,
            n_action_steps=4,
            n_latency_steps=0,  # 延迟步数, 目前不支持延迟
            fps=None,   # 视频帧率
            crf=22,     # 视频质量参数
            past_action=False,
            tqdm_interval_sec=5.0,
            n_envs=None # 并行个数, 不支持并行
        ):
        super().__init__(output_dir)

        env_n_obs_steps = n_obs_steps + n_latency_steps
        env_n_action_steps = n_action_steps

        # self.env = gym.make(env_name, render_mode='rgb_array')
        env = gym.make(env_name)
        print(f"using env: {env_name}")

        # 直接初始化环境 (并行化需要完全重建多个环境实例, 在run函数中实现)
        self.env = MultiStepWrapper(
            env=env,
            n_obs_steps=env_n_obs_steps,
            n_action_steps=env_n_action_steps,
            max_episode_steps=max_steps
        )

        self.n_train = n_train
        self.n_train_vis = n_train_vis
        self.train_start_seed = train_start_seed  
        self.n_test = n_test
        self.n_test_vis = n_test_vis
        self.test_start_seed = test_start_seed
        self.max_steps = max_steps
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.n_latency_steps = n_latency_steps
        self.fps = fps
        self.crf = crf
        self.past_action = past_action
        self.tqdm_interval_sec = tqdm_interval_sec
        self.n_envs = n_envs
    
    def run(self, policy: BaseLowdimPolicy, **env_kwargs):
        dtype = policy.dtype
        env = self.env

        # 创建一个字典来存储所有评估运行的结果
        all_rewards = collections.defaultdict(list)

        # ------------------- 训练环境评估 -------------------
        # print(f"Running {self.n_train} train episodes...")
        for i in tqdm.tqdm(range(self.n_train), desc="Train Evaluation", 
                           leave=False, mininterval=self.tqdm_interval_sec):
            seed = self.train_start_seed + i
            # 现在直接调用 env.reset()，传入新的 seed
            max_reward = self._run_one_episode(env, policy, seed)
            all_rewards['train/'].append(max_reward)

        # ------------------- 测试环境评估 -------------------
        # print(f"Running {self.n_test} test episodes...")
        for i in tqdm.tqdm(range(self.n_test), desc="Test Evaluation", 
                           leave=False, mininterval=self.tqdm_interval_sec):
            seed = self.test_start_seed + i
            max_reward = self._run_one_episode(env, policy, seed)
            all_rewards['test/'].append(max_reward)

        # ------------------- 日志记录 -------------------
        log_data = dict()
        # 计算并记录平均分数
        for prefix, rewards_list in all_rewards.items():
            name = prefix + 'mean_score'
            value = np.mean(rewards_list)
            log_data[name] = value
            print(f"{name}: {value}")

        return log_data

    def _run_one_episode(self, env:MultiStepWrapper, policy: BaseLowdimPolicy, seed: int, **env_kwargs):
        """
        辅助函数，用于运行一个完整的 episode
        """
        obs_dict, _ = env.reset(seed=seed, options={})
        policy.reset()
        
        rewards = list()
        done = False
        
        while not done:
            # 将 'observation', 'desired_goal' 拼接成一个向量
            obs = np.concatenate([
                obs_dict['observation'],
                obs_dict['desired_goal']
            ], axis=-1).astype(np.float32)

            # 准备策略输入：增加一个 batch 维度
            np_obs_dict = {'obs': obs[np.newaxis, ...]}
            
            # 转换到 PyTorch Tensor
            obs_dict_torch = dict_apply(np_obs_dict,
                lambda x: torch.from_numpy(x).to(
                    device=policy.device, dtype=policy.dtype))
            
            with torch.no_grad():
                action_dict = policy.predict_action(obs_dict_torch)

            np_action_dict = dict_apply(action_dict,
                lambda x: x.detach().to('cpu').numpy())
            
            # 从 batch 中取出动作
            action = np_action_dict['action'][0]

            # 5. 与环境交互
            obs_dict, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            rewards.append(reward)

        # 返回这个 episode 的最大奖励
        return np.max(rewards)
    
# ========= 多环境并行版本 ===========
class MultiSurenvStateRunner(BaseLowdimRunner):
    def __init__(self,
                 output_dir,
                 env_name,
                 n_train=10,
                 n_train_vis=0,
                 train_start_seed=0,
                 n_test=50,
                 n_test_vis=0,
                 test_start_seed=10000,
                 max_steps=100,
                 n_obs_steps=4,
                 n_action_steps=4,
                 n_latency_steps=0,
                 past_action=False,
                 fps=None,   # 视频帧率
                 crf=22,     # 视频质量参数
                 tqdm_interval_sec=5.0,
                 n_envs=None # 并行环境数
                ):
        super().__init__(output_dir)

        if n_envs is None:
            n_envs = n_train + n_test

        env_n_obs_steps = n_obs_steps + n_latency_steps
        env_n_action_steps = n_action_steps
        
        # 1. 创建环境工厂函数 env_fn
        def env_fn():
            import sim_envs.gymnasium_utils  # 确保注册了环境

            # 重要：为了让 PyBullet 能并行，必须使用无头模式
            env = gym.make(env_name, render_mode='rgb_array')

            return MultiStepWrapper(
                env=env,
                n_obs_steps=env_n_obs_steps,
                n_action_steps=env_n_action_steps,
                max_episode_steps=max_steps
            )
        
        # 2. 创建并配置并行环境
        env_fns = [env_fn] * n_envs
        env_seeds = list()
        env_prefixs = list()

        for i in range(n_train):
            env_seeds.append(train_start_seed + i)
            env_prefixs.append('train/')

        for i in range(n_test):
            env_seeds.append(test_start_seed + i)
            env_prefixs.append('test/')

        # 创建并行环境
        self.env = AsyncVectorEnv(env_fns, context='spawn')
        
        self.n_train = n_train
        self.n_train_vis = n_train_vis
        self.train_start_seed = train_start_seed  
        self.n_test = n_test
        self.n_test_vis = n_test_vis
        self.test_start_seed = test_start_seed
        self.max_steps = max_steps
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.n_latency_steps = n_latency_steps
        self.fps = fps
        self.crf = crf
        self.past_action = past_action
        self.tqdm_interval_sec = tqdm_interval_sec
        self.n_envs = n_envs

        # 保存用于并行执行的属性
        self.env_prefixs = env_prefixs
        self.env_seeds = env_seeds

    def run(self, policy: BaseLowdimPolicy):
        dtype = policy.dtype
        env = self.env

        # 3. 实现分块(Chunking)并行执行
        n_inits = len(self.env_seeds)
        n_envs = env.num_envs
        n_chunks = math.ceil(n_inits / n_envs)

        all_video_paths = [None] * n_inits
        all_rewards = [None] * n_inits

        with tqdm.tqdm(total=n_inits, desc="Rollout Episodes") as pbar:
            for chunk_idx in range(n_chunks):
                start = chunk_idx * n_envs
                end = min(n_inits, start + n_envs)
                this_global_slice = slice(start, end)
                this_n_active_envs = end - start
                this_local_slice = slice(0,this_n_active_envs)        

                # 获取当前块需要的所有种子
                this_seeds = self.env_seeds[this_global_slice]
                # print(f"Chunk {chunk_idx+1}/{n_chunks}, seeds: {this_seeds}")

                # 开始并行 rollout
                # AsyncVectorEnv 会自动将列表中的每个种子分配给对应的子环境
                obs_dict, info = env.reset(seed=this_seeds)
                policy.reset()

                previous_done = np.zeros(this_n_active_envs, dtype=bool)

                step_idx = 0
                while not np.all(previous_done):
                    # 限制最大步数，防止无限循环
                    if step_idx >= self.max_steps:
                        break
                    # 4. 处理批量数据 (obs_dict 的值现在是带有 batch 维度的数组)
                    obs = np.concatenate([
                        obs_dict['observation'],
                        obs_dict['desired_goal']
                    ], axis=-1).astype(np.float32)

                    # 准备策略输入：现在已经有 batch 维度，不再需要 np.newaxis
                    np_obs_dict = {'obs': obs}
                    
                    obs_dict_torch = dict_apply(np_obs_dict,
                        lambda x: torch.from_numpy(x).to(
                            device=policy.device, dtype=policy.dtype))
                    
                    with torch.no_grad():
                        action_dict = policy.predict_action(obs_dict_torch)

                    np_action_dict = dict_apply(action_dict,
                        lambda x: x.detach().to('cpu').numpy())
                    
                    action = np_action_dict['action']

                    padded_action = action
                    # 只有在当前块的任务数小于总并行环境数时，才需要填充
                    if this_n_active_envs < n_envs:
                        # 创建一个用于填充的“虚拟”动作（通常用0填充）
                        # 我们从环境的 action_space 获取正确的形状和数据类型
                        dummy_action_shape = (n_envs - this_n_active_envs,) + env.single_action_space.shape
                        dummy_action = np.zeros(dummy_action_shape, dtype=env.single_action_space.dtype)
                        
                        # 将真实动作和虚拟动作拼接在一起
                        padded_action = np.concatenate([action, dummy_action], axis=0)
                    
                    # 使用填充后的 action 调用 env.step，确保发送了 n_envs 个动作
                    obs_dict_full, reward_full, terminated_full, truncated_full, info_full = env.step(padded_action)

                    obs_dict = {key: value[:this_n_active_envs] for key, value in obs_dict_full.items()}
                    reward = reward_full[:this_n_active_envs]
                    terminated = terminated_full[:this_n_active_envs]
                    truncated = truncated_full[:this_n_active_envs]
                    info = info_full[:this_n_active_envs]

                    # 现在，所有的变量都具有正确的长度 this_n_active_envs
                    done = np.logical_or(terminated, truncated)
                    
                    # 3. 核心逻辑：计算“刚刚”完成的环境数量
                    #    (当前已完成 但 上一步未完成)
                    newly_done = np.logical_and(done, np.logical_not(previous_done))
                    
                    # 4. 根据“刚刚”完成的数量来更新总进度条
                    pbar.update(np.sum(newly_done))

                    # 更新“上一步”的完成状态追踪器，为下一次循环做准备
                    previous_done = done
                    step_idx += 1

                # 收集结果 (只收集奖励)
                this_rewards = env.call('get_rewards')[:len(this_seeds)]
                all_rewards[this_global_slice] = this_rewards

        # 日志记录 (只记录分数)
        log_data = dict()
        agg_rewards = collections.defaultdict(list)

        for i in range(n_inits):
            prefix = self.env_prefixs[i]
            max_reward = np.max(all_rewards[i])
            agg_rewards[prefix].append(max_reward)

        for prefix, rewards_list in agg_rewards.items():
            name = prefix + 'mean_score'
            value = np.mean(rewards_list)
            log_data[name] = value
            print(f"{name}: {value}")

        return log_data
    
    def close(self):
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()


if __name__ == "__main__":
    from diffusion_policy.const import DP_ROOT_DIR
    from diffusion_policy.policy.radom_policy import RandomPolicy

    n_obs_steps = 4
    n_action_steps = 4
    output_dir = DP_ROOT_DIR / 'data/tmp/test_runner'


    temp_env = gym.make('GoalNeedlePick-v0')
    model = RandomPolicy(
        action_space=temp_env.action_space,
        n_action_steps=n_action_steps
    )
    temp_env.close()

    env_runner = MultiSurenvStateRunner(
        output_dir=output_dir,
        env_name='GoalNeedlePick-v0',
        n_train=6,
        train_start_seed=0,
        n_test=4,
        test_start_seed=100,
        max_steps=50,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        n_envs=4  # 使用4个并行环境
    )

    print("\nStarting Runner test...")
    # --- 运行测试 ---
    try:
        log_data = env_runner.run(policy=model)
    finally:
        # 无论 run 方法是成功还是失败，这部分代码都保证会被执行
        print("Closing the environment runner...")
        env_runner.close()

    print("\nRunner test finished successfully!")
    print("Logged data:")
    print(log_data)

    # --- 清理临时文件 ---
    if pathlib.Path(output_dir).exists():
        shutil.rmtree(pathlib.Path(output_dir))
        print(f"Removed temporary directory: {output_dir}")