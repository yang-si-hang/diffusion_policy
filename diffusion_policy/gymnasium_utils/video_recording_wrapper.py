"""
copy from diffusion_policy.gymnasium_utils.video_recording_wrapper
包装一个gym环境, 使其能够录制视频
"""
from pathlib import Path
import os
import gymnasium as gym
import numpy as np
from diffusion_policy.common.video_recorder import VideoRecorder


class VideoRecordingWrapper(gym.Wrapper):
    def __init__(self, env, fps, crf=22):
        """
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        assert env.render_mode == "rgb_array", \
            f"Expected render_mode='rgb_array', but got {env.render_mode}"

        self.fps = fps
        self.crf = crf
        self.video_recorder = None
        self._is_recording = False
        self._video_path = None
    
    def enable_recording(self, file_path=None):
        """
        外部调用的主要接口。
        由 call_each 调用，每个环境接收自己的 file_path。
        """
        if file_path is not None:
            self._video_path = file_path
            self._is_recording = True
        else:
            self._is_recording = False

    def _start_video_recorder_if_needed(self):
        if self._is_recording and self.video_recorder is None:
            self.video_recorder = VideoRecorder.create_h264(
                fps=self.fps, crf=self.crf
            )
            self.video_recorder.start(self._video_path)

    def _capture_frame(self):
        """捕获并处理当前环境帧"""
        if not self._is_recording:
            return

        self._start_video_recorder_if_needed() # 确保 recorder 已启动

        # 调用基础环境的 render 方法
        frame = self.env.render()
        
        # 处理 render 可能返回元组的情况 (健壮性)
        if isinstance(frame, tuple):
            frame = frame[0]
        
        if isinstance(frame, np.ndarray):
            self.video_recorder.write_frame(frame)
        else:
            print(f"Warning: env.render() returned an unexpected type: {type(frame)}")

    def reset(self, **kwargs):
        # 在 reset 时，如果上一个 episode 正在录制，则需要先停止它
        self.close_video_recorder()

        obs, info = super().reset(**kwargs)
        
        # reset 后立即捕获第一帧
        self._capture_frame()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        
        done = terminated or truncated

        if self._is_recording:
            if done:
                info['_video_path'] = self._video_path
                self.close_video_recorder()
                self._is_recording = False
                self._video_path = None
            else:
                self._capture_frame()
            
        return obs, reward, terminated, truncated, info

    def close_video_recorder(self):
        """ 停止录像机并重置状态 """
        if self.video_recorder is not None:
            self.video_recorder.stop()
            self.video_recorder = None

    def close(self):
        """关闭环境时，确保视频被保存"""
        self.close_video_recorder()
        super().close()

    def get_rewards(self):
        """
        显式地定义 get_rewards 方法, 并将调用传递给内部包裹的环境
        """
        return self.env.get_rewards()
    
    def __getattr__(self, name):
        """
        当在 VideoRecordingWrapper 实例上找不到属性 'name' 时，此方法会被自动调用
        它会尝试从被包装的内部环境 (self.env) 中获取该属性
        """
        return getattr(self.env, name)