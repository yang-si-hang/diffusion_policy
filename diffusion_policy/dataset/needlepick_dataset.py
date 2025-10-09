""" Dataset for SurEnv task, copy from PushT dataset
"""
import os
from typing import Dict
import torch
import numpy as np
import copy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset


class LowdimDataset(BaseLowdimDataset):
    def __init__(self,
            zarr_path,
            horizon=1,
            pad_before=0,
            pad_after=0,
            obs_keys=('keypoint'),
            state_keys=('state'),
            act_keys=('action'),
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None
            ):
        super().__init__()

        all_keys = list(obs_keys) + list(state_keys) + list(act_keys)
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=all_keys)

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask
            )
        self.obs_keys = obs_keys
        self.state_keys = state_keys
        self.act_keys = act_keys
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        data = self._sample_to_data(self.replay_buffer)
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer
    
    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer[self.act_keys])

    def _sample_to_data(self, sample):
        obs_data_list = [sample[key] for key in self.obs_keys]
        obs = np.concatenate(obs_data_list, axis=-1).astype(np.float32)
        # print(f"obs dim: {obs.shape}")

        act_data_list = [sample[key] for key in self.act_keys]
        act = np.concatenate(act_data_list, axis=-1).astype(np.float32)
        # print(f"act dim: {act.shape}")
        data = {
            'obs': obs, # T, D_o
            'action': act, # T, D_a
        }
        return data

    def __len__(self) -> int:
        return len(self.sampler)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)

        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data
    

# ========= Dataset Inspection Function =========
from torch.utils.data import DataLoader
def inspect_dataset(dataset: LowdimDataset):
    """
    一个用于检查和打印 Diffusion Policy 数据集信息的函数。
    """
    print("-" * 50)
    print("Inspecting Dataset...")
    print("-" * 50)

    # 2. 检查数据集的总长度
    try:
        num_samples = len(dataset)
        print(f"✅ Total number of samples in the dataset: {num_samples}")
        if num_samples == 0:
            print("⚠️ Warning: The dataset is empty! Check your zarr_path and masks.")
            return
    except Exception as e:
        print(f"❌ Error getting dataset length: {e}")
        return

    # 3. 取出几个样本进行详细检查
    indices_to_check = [0, num_samples // 2, num_samples - 1]
    
    for i, idx in enumerate(indices_to_check):
        print(f"\n--- Inspecting sample at index {idx} ---")
        try:
            # __getitem__ 在这里被调用
            sample = dataset[idx]
            
            print(f"  Sample is a dictionary with keys: {list(sample.keys())}")
            
            # 检查 'obs'
            if 'obs' in sample:
                obs_tensor = sample['obs']
                print(f"  Key 'obs':")
                print(f"    - DType: {obs_tensor.dtype}")
                print(f"    - Shape: {obs_tensor.shape}  <-- Shape should be (T, D_obs)")
            else:
                print("  Key 'obs' not found!")

            # 检查 'action'
            if 'action' in sample:
                action_tensor = sample['action']
                print(f"  Key 'action':")
                print(f"    - DType: {action_tensor.dtype}")
                print(f"    - Shape: {action_tensor.shape}  <-- Shape should be (T, D_act)")
            else:
                print("  Key 'action' not found!")
            
            # 解释时间维度 T
            if 'obs' in sample:
                T = obs_tensor.shape[0]
                expected_T = dataset.pad_before + dataset.horizon + dataset.pad_after
                print(f"    - Time dimension (T) is {T}.")
                print(f"    - Expected T = pad_before({dataset.pad_before}) + horizon({dataset.horizon}) + pad_after({dataset.pad_after}) = {expected_T}")
                if T == expected_T:
                    print("    - ✅ Time dimension matches configuration.")
                else:
                    print("    - ❌ Warning: Time dimension MISMATCH!")

        except IndexError:
            print(f"  Could not get sample at index {idx}. This might happen with very small datasets.")
        except Exception as e:
            print(f"  ❌ Error getting or inspecting sample at index {idx}: {e}")

    # 4. (可选) 模拟 DataLoader
    print("\n--- Simulating DataLoader ---")
    try:
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
        # 只看一个 batch
        batch = next(iter(dataloader))
        print("Successfully created a batch using DataLoader.")
        print(f"Batch is a dictionary with keys: {list(batch.keys())}")
        
        obs_batch = batch['obs']
        act_batch = batch['action']
        
        print(f"  Shape of 'obs' batch: {obs_batch.shape}  <-- Shape should be (B, T, D_obs)")
        print(f"  Shape of 'action' batch: {act_batch.shape}  <-- Shape should be (B, T, D_act)")
        print("  ✅ DataLoader simulation successful.")

    except Exception as e:
        print(f"  ❌ Error during DataLoader simulation: {e}")

    print("-" * 50)


if __name__ == '__main__':
    from diffusion_policy.const import DP_ROOT_DIR
    ZARR_FILE_PATH = os.path.join(DP_ROOT_DIR, 'data/demo/needlepick/needlepick_random_1000.zarr')  # ‼️ 修改为你的 Zarr 文件路径

    # 和你训练时使用的参数保持一致
    HORIZON = 16
    PAD_BEFORE = 1
    PAD_AFTER = 7
    
    # 确保你的 obs_keys, state_keys, act_keys 和数据中的键匹配
    OBS_KEYS = ('observation.observation','observation.desired_goal',)
    STATE_KEYS = ('observation.achieved_goal',)
    ACT_KEYS = ('action',)

    # ===============================================================
    
    # 检查 Zarr 文件是否存在
    if not os.path.exists(ZARR_FILE_PATH):
        print(f"❌ Error: Zarr file not found at '{ZARR_FILE_PATH}'")
        print("Please update the ZARR_FILE_PATH variable in the script.")
    else:
        print(f"Loading dataset from: {ZARR_FILE_PATH}")
        # 初始化数据集
        my_dataset = LowdimDataset(
            zarr_path=ZARR_FILE_PATH,
            horizon=HORIZON,
            pad_before=PAD_BEFORE,
            pad_after=PAD_AFTER,
            obs_keys=OBS_KEYS,
            state_keys=STATE_KEYS,
            act_keys=ACT_KEYS,
            max_train_episodes=500,
            val_ratio=0.0 # 设为 0.0 来检查整个训练集
        )
        
        # 运行检查函数
        inspect_dataset(my_dataset)