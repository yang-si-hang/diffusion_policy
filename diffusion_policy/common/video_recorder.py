"""
Video recording utility using PyAV.
used by VideoRecordingWrapper.
"""
import numpy as np
import av
import os


class VideoRecorder:
    def __init__(self,
        fps,
        codec,
        input_pix_fmt,
        # options for codec
        **kwargs
    ):
        self.fps = fps
        self.codec = codec
        self.input_pix_fmt = input_pix_fmt
        self.kwargs = kwargs
        self._reset_state()
    
    def _reset_state(self):
        self.container = None
        self.stream = None
        self.is_open = False

    @classmethod
    def create_h264(cls,
            fps,
            codec='h264',
            input_pix_fmt='rgb24',
            output_pix_fmt='yuv420p',
            crf=22, # 使用你 runner 中的 crf 参数
            profile='high',
            **kwargs
        ):
        # 确保目录存在
        # os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        obj = cls(
            fps=fps,
            codec=codec,
            input_pix_fmt=input_pix_fmt,
            pix_fmt=output_pix_fmt,
            options={
                'crf': str(crf),
                'profile': profile
            },
            **kwargs
        )
        return obj

    def __del__(self):
        self.stop()

    def is_ready(self):
        return self.is_open

    def start(self, file_path):
        if self.is_ready():
            self.stop()
        
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        self.container = av.open(file_path, mode='w')
        self.stream = self.container.add_stream(self.codec, rate=self.fps)
        codec_context = self.stream.codec_context
        for k, v in self.kwargs.items():
            setattr(codec_context, k, v)
        self.is_open = True
    
    def write_frame(self, img: np.ndarray):
        if not self.is_ready():
            raise RuntimeError('Must run start() before writing!')
        
        if self.stream.width is None:
            h, w, c = img.shape
            self.stream.width = w
            self.stream.height = h

        assert img.shape[1] == self.stream.width
        assert img.shape[0] == self.stream.height

        frame = av.VideoFrame.from_ndarray(img, format=self.input_pix_fmt)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def stop(self):
        if not self.is_ready():
            return

        # Flush stream
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
            # Close the file
            self.container.close()
        except Exception as e:
            print(f"Error closing video file: {e}")
        finally:
            self._reset_state()