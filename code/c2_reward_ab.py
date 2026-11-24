r"""C2 第 3 条：改一个奖励权重，A/B 各 3 个种子，自己判断差异是不是噪声。

作用
    同一任务、同一 num_envs、同一步数，唯一改动是
    rewards.end_effector_position_tracking.weight（-0.2 → -20.0）。
    两个配置各跑 3 个种子（0/1/2），用随机动作跑 600 步，
    打印每个种子的各奖励分项均值，供你自己算"均值差 vs 噪声"。

为什么
    单次差异可能只是种子波动（A5 已证明）。要判断"改奖励是否真的改变了
    环境行为"，必须看 3 个种子的均值差是否远大于种子间波动。
    随机动作是刻意的：隔离策略质量，只看奖励结构对不同行为的区分度。
    边界：本实验证明"奖励数值按预期改变"，不证明"训练后的策略变了"。

对项目的作用
    C2 第 3 条的可复现证据；这套判断纪律在 C3 改自定义任务奖励、
    以及后面机械臂 ACT 评测里还会复用。

运行（PowerShell）
    . D:\work\embodied-intelligence\scripts\activate.ps1
    Set-Location D:\isaac\work
    python D:\work\embodied-intelligence\code\c2_reward_ab.py
"""

import json
from pathlib import Path

from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True)
simulation_app = launcher.app

import torch
import isaaclab_tasks  # noqa: F401  触发任务注册
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import configclass
from isaaclab_tasks.core.reach.config.franka.franka_reach_env_cfg import FrankaReachEnvCfg
from isaaclab_tasks.utils.hydra import resolve_presets

SEEDS = [0, 1, 2]
NUM_ENVS = 256
STEPS = 600
OUT = Path(r"D:\isaac\work\c2_reward_ab_user.json")


@configclass
class CfgBaseline(FrankaReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = NUM_ENVS
        self.sim.device = "cuda:0"


@configclass
class CfgWeight100(FrankaReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = NUM_ENVS
        self.sim.device = "cuda:0"
        self.rewards.end_effector_position_tracking.weight = -20.0


def run_one(cfg_cls, seed):
    cfg = resolve_presets(cfg_cls())
    cfg.seed = seed            # 种子在环境初始化时统一设到 torch/numpy/random/warp
    env = ManagerBasedRLEnv(cfg=cfg)
    env.reset()

    terms = list(env.reward_manager.active_terms)   # 顺序与 _step_reward 第二维一致
    term_sum = {t: 0.0 for t in terms}
    rew_sum = 0.0
    for _ in range(STEPS):
        with torch.inference_mode():
            actions = 2.0 * torch.rand(env.action_space.shape, device=env.device) - 1.0
            _, rew, _, _, _ = env.step(actions)
            rew_sum += float(rew.mean())
            sr = env.reward_manager._step_reward        # 形状 (num_envs, num_terms)
            for i, t in enumerate(terms):
                term_sum[t] += float(sr[:, i].mean())
    env.close()

    return {
        "seed": seed,
        "mean_reward": rew_sum / STEPS,
        "per_term": {t: v / STEPS for t, v in term_sum.items()},
    }


def main():
    results = {}
    for name, cfg_cls in (("baseline", CfgBaseline), ("weight_x100", CfgWeight100)):
        results[name] = []
        for seed in SEEDS:
            print(f"\n[{name}] seed={seed} ...", flush=True)
            r = run_one(cfg_cls, seed)
            results[name].append(r)
            print(f"  总奖励均值 {r['mean_reward']:+.5f}")
            for t, v in r["per_term"].items():
                print(f"    {t:<40} {v:+.6f}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已存 {OUT}")
    print("\n脚本到此为止。下面的判断你自己算（别写进程序）：")
    print("  1) 两个配置各 3 个种子的均值、样本标准差（ddof=1）")
    print("  2) 均值差；噪声取两组 std 中较大的那个")
    print("  3) 差 / 噪声；>1 才算有影响；未改的项应该≈0")

    simulation_app.close()


if __name__ == "__main__":
    main()
