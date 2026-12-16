"""RSL-RL PPO runner config, sized for a 12 GB VRAM laptop GPU.

num_envs is set in env_cfg / train.py. On the verified machine
(RTX 4080 Laptop 12 GB) X2 stairs ran 2048 envs; Stage A standing
is the same scene cost, so 2048 is the default in the README,
drop to 1024 on CUDA out-of-memory.

v11 Stage B PPO (stage="walk"): init_noise_std 0.25 (v3; v2 0.3), entropy_coef
0.001, learning_rate 7e-4, clip_actions=1.0, save every 50.
Stage A PPO changes (stage="stand"): init_noise_std 1.0 -> 0.4,
entropy_coef 0.005 -> 0.001, learning_rate 1e-3 -> 7e-4,
clip_actions=1.0 (raw action clip inside RslRlVecEnvWrapper;
train.py/eval scripts must pass it to the wrapper), save every
50 iterations for checkpoint selection. v10 ended at noise std
0.89 / entropy 18.8; Stage A must converge to quiet actions.

Observation normalization stays OFF on purpose: the v8 flat
checkpoint was trained without it, and export_onnx.py exports the
raw actor MLP. Turning it on would change the input distribution
on resume and silently break ONNX/MuJoCo parity unless the
normalizer is exported too. Revisit only from scratch with an
export change.
"""

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


def make_runner_cfg(experiment_name: str, max_iterations: int,
                    stage: str = "default") -> RslRlOnPolicyRunnerCfg:
    stand = stage in ("stand", "walk")
    noise_std = 0.25 if stage == "walk" else 0.4  # v3: was 0.3
    return RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=max_iterations,
        save_interval=50 if stand else 100,
        experiment_name=experiment_name,
        obs_groups={"policy": ["policy"], "critic": ["policy"]},
        # Raw-action clip [-1, 1]; None = no clipping (old stages).
        # Requires train/eval to pass clip_actions to the wrapper.
        clip_actions=1.0 if stand else None,
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=noise_std if stand else 1.0,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.001 if stand else 0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=7.0e-4 if stand else 1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
