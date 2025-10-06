"""random policy for testing purposes"""
import torch


class RandomPolicy:
    def __init__(self, action_space, n_action_steps):
        self.action_space = action_space
        self.n_action_steps = n_action_steps
        self.device = torch.device('cpu')
        self.dtype = torch.float32

    def predict_action(self, obs_dict):
        # 接收一个字典，其值为 PyTorch Tensor
        # 我们需要获取 batch size
        batch_size = obs_dict['obs'].shape[0]
        
        # 生成随机动作
        action_shape = (batch_size, self.n_action_steps) + self.action_space.shape
        # 在 CPU 上生成随机动作
        random_action = torch.rand(size=action_shape, device=self.device, dtype=self.dtype)
        # 将动作缩放到动作空间范围内
        low = torch.from_numpy(self.action_space.low).to(self.device, self.dtype)
        high = torch.from_numpy(self.action_space.high).to(self.device, self.dtype)
        scaled_action = low + (high - low) * random_action
        
        # 必须返回一个包含 'action'键 的字典
        return {'action': scaled_action}

    def reset(self):
        pass