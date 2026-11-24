"""C2 第 2 条：给 Reach 加一个观测项 joint_effort，看策略输入 32 → 39"""
from isaaclab_tasks.utils.hydra import resolve_presets
import sys

# 1) 必须最先启动仿真应用（在所有 isaaclab/torch import 之前）
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True)
simulation_app = launcher.app

# 2) 应用起来之后，才能 import 这些
import torch  # noqa: F401
import isaaclab_tasks  # noqa: F401  触发任务注册
import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.core.reach.config.franka.franka_reach_env_cfg import FrankaReachEnvCfg


def show_obs_dim(tag, cfg):
    env = ManagerBasedRLEnv(cfg=resolve_presets(cfg))
    obs, _ = env.reset()
    dim = obs["policy"].shape[-1]
    terms = [k for k in vars(cfg.observations.policy)
             if not k.startswith("_") and hasattr(getattr(cfg.observations.policy, k), "func")]
    print(f"[{tag}] 观测项数 {len(terms)}  policy 维度 {dim}")
    env.close()
    return dim


# 3) 基线：原版配置，什么都不改
base_cfg = FrankaReachEnvCfg()
base_cfg.scene.num_envs = 64
base_cfg.sim.device = "cuda:0"


# 4) 子类：只多加一项观测（7 个 panda 手臂关节的力矩）
@configclass
class ObsPlusCfg(FrankaReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.sim.device = "cuda:0"
        self.observations.policy.joint_effort = ObsTerm(
            func=mdp.joint_effort,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
        )


d1 = show_obs_dim("baseline 原版", base_cfg)
d2 = show_obs_dim("加了 joint_effort", ObsPlusCfg())
print(f"\n验收第 2 条：{d1} → {d2}（{d2 - d1:+d}，预期 +7）")

simulation_app.close()