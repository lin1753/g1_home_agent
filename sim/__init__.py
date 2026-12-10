import os

# 必须在任何子模块 import mujoco 之前设置离屏 EGL 渲染后端
os.environ.setdefault("MUJOCO_GL", "egl")
