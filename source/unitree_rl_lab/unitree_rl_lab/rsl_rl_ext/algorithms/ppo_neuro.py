# -----------------------------------------------------------------------------
# PPONeuro – PPO for Theory-First ActorCriticNeuro (2024/2025 validation)
# -----------------------------------------------------------------------------

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO


class PPONeuro(PPO):
    """PPO variant for the theory-first ActorCriticNeuro.

    Main neuro losses
    -----------------
    - L_orth       : weak structural prior for n_t / m_t split
    - L_tau        : regularizes evidence accumulation timescale
    - L_gate_ent   : encourages non-degenerate commitment gate
    - L_cov        : optional, usually set to 0 or very small in current version

    Notes
    -----
    - No hidden-state reset is needed: the current policy performs explicit
      accumulation inside the observation history window.
    - alpha is interpreted as a commitment variable, not a safe/exec mixer.
    """

    def __init__(
        self,
        policy,
        orth_coef=0.01,
        cov_coef=0.0,
        tau_coef=0.1,
        gate_entropy_coef=0.001,
        orth_warmup_iters=0,
        **kwargs,
    ):
        super().__init__(policy, **kwargs)
        self.orth_coef = orth_coef
        self.cov_coef = cov_coef
        self.tau_coef = tau_coef
        self.gate_entropy_coef = gate_entropy_coef
        self.orth_warmup_iters = orth_warmup_iters
        self._update_count = 0

        # Persistent z_acc state management
        self._persistent_z_acc = getattr(policy, 'persistent_z_acc', False)
        self._z_acc_state = None  # [num_envs, z_acc_dim], lazy init

    # ------------------------------------------------------------------
    # Storage: pass z_acc_dim when persistent
    # ------------------------------------------------------------------
    def init_storage(
        self, training_type, num_envs, num_transitions_per_env,
        actor_obs_shape, critic_obs_shape, actions_shape
    ):
        from rsl_rl.storage import RolloutStorage
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None

        z_acc_dim = None
        if self._persistent_z_acc:
            z_acc_dim = self.policy.z_acc_dim
            self._z_acc_state = torch.zeros(
                num_envs, z_acc_dim, device=self.device)
            self._z_acc_buffer = torch.zeros(
                num_transitions_per_env, num_envs, z_acc_dim, device=self.device)
            # Expand actor obs shape to carry z_acc alongside observations
            actor_obs_shape = [actor_obs_shape[0] + z_acc_dim]

        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Rollout act: pass z_acc_prev to policy and store in transition
    # ------------------------------------------------------------------
    def act(self, obs, critic_obs):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()

        # Pass persistent z_acc to policy before act
        z_acc_input = None
        if self._persistent_z_acc and self._z_acc_state is not None:
            z_acc_input = self._z_acc_state.clone()
            self.policy._z_acc_persistent = z_acc_input
            self._z_acc_buffer[self.storage.step].copy_(self._z_acc_state)
        self.policy._in_rollout = True  # enable persistent z_acc for rollout

        self.transition.actions = self.policy.act(
            obs, critic_obs=critic_obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(
            self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()

        # Save z_acc output for next step
        if self._persistent_z_acc and hasattr(self.policy, 'last_z_acc'):
            self._z_acc_state = self.policy.last_z_acc.detach()

        # Append z_acc INPUT to obs so PPO update gets correct z_acc_init
        if z_acc_input is not None:
            obs = torch.cat([obs, z_acc_input], dim=-1)

        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        return self.transition.actions

    # ------------------------------------------------------------------
    # Environment step: reset z_acc for done environments
    # ------------------------------------------------------------------
    def process_env_step(self, rewards, dones, infos):
        super().process_env_step(rewards, dones, infos)
        if self._persistent_z_acc and self._z_acc_state is not None:
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if len(done_ids) > 0:
                self._z_acc_state[done_ids] = 0.0

    def update(self):  # noqa: C901
        # Disable persistent z_acc for update mini-batches (different batch size)
        self.policy._in_rollout = False
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0

        # Neuro losses
        mean_orth_loss = 0.0
        mean_orth_loss_scaled = 0.0
        mean_cov_loss = 0.0
        mean_tau_loss = 0.0
        mean_gate_ent_loss = 0.0

        # RND loss
        if self.rnd:
            mean_rnd_loss = 0.0
        else:
            mean_rnd_loss = None

        # Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0.0
        else:
            mean_symmetry_loss = None

        # Generator
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
        ) in generator:

            num_aug = 1
            original_batch_size = obs_batch.shape[0]

            # Normalize advantages per mini-batch if requested
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (
                        (advantages_batch - advantages_batch.mean())
                        / (advantages_batch.std() + 1e-8)
                    )

            # ------------------------------------------------------------------
            # No hidden-state reset here:
            # current ActorCriticNeuro does explicit accumulation over history
            # inside act(), so there is no cross-mini-batch z_acc state to clear.
            # ------------------------------------------------------------------

            # Symmetry augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]

                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                    obs_type="policy",
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch,
                    actions=None,
                    env=self.symmetry["_env"],
                    obs_type="critic",
                )

                num_aug = int(obs_batch.shape[0] / original_batch_size)

                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # ------------------------------------------------------------------
            # Recompute current action log prob / value / entropy
            # ------------------------------------------------------------------
            self.policy.act(
                obs_batch,
                critic_obs=critic_obs_batch,
                masks=masks_batch,
                hidden_states=hid_states_batch[0],
            )
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)

            value_batch = self.policy.evaluate(
                critic_obs_batch,
                masks=masks_batch,
                hidden_states=hid_states_batch[1],
            )

            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # ------------------------------------------------------------------
            # Adaptive KL schedule
            # ------------------------------------------------------------------
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (
                            torch.square(old_sigma_batch)
                            + torch.square(old_mu_batch - mu_batch)
                        ) / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # ------------------------------------------------------------------
            # PPO surrogate loss
            # ------------------------------------------------------------------
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # ------------------------------------------------------------------
            # Value loss
            # ------------------------------------------------------------------
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # ------------------------------------------------------------------
            # Base PPO loss
            # ------------------------------------------------------------------
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
            )

            # ------------------------------------------------------------------
            # Neuro losses
            # ------------------------------------------------------------------
            if self.orth_warmup_iters > 0:
                progress = min(self._update_count / self.orth_warmup_iters, 1.0)
                eff_orth_coef = self.orth_coef * progress
            else:
                eff_orth_coef = self.orth_coef

            loss_orth = torch.tensor(0.0, device=self.device)
            if eff_orth_coef > 0.0 and hasattr(self.policy, "compute_l_orth"):
                loss_orth = self.policy.compute_l_orth()

            loss_tau = torch.tensor(0.0, device=self.device)
            if self.tau_coef > 0.0 and hasattr(self.policy, "compute_l_tau"):
                loss_tau = self.policy.compute_l_tau()

            loss_gate_ent = torch.tensor(0.0, device=self.device)
            if self.gate_entropy_coef > 0.0 and hasattr(self.policy, "compute_gate_entropy"):
                loss_gate_ent = self.policy.compute_gate_entropy()

            loss_cov = torch.tensor(0.0, device=self.device)
            if self.cov_coef > 0.0 and hasattr(self.policy, "compute_l_cov"):
                loss_cov = self.policy.compute_l_cov()

            loss += (
                eff_orth_coef * loss_orth
                + self.cov_coef * loss_cov
                + self.tau_coef * loss_tau
                + self.gate_entropy_coef * loss_gate_ent
            )

            # ------------------------------------------------------------------
            # Symmetry loss
            # ------------------------------------------------------------------
            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch,
                        actions=None,
                        env=self.symmetry["_env"],
                        obs_type="policy",
                    )
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None,
                    actions=action_mean_orig,
                    env=self.symmetry["_env"],
                    obs_type="policy",
                )

                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:],
                    actions_mean_symm_batch.detach()[original_batch_size:],
                )

                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # ------------------------------------------------------------------
            # RND loss
            # ------------------------------------------------------------------
            if self.rnd:
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # ------------------------------------------------------------------
            # Backward
            # ------------------------------------------------------------------
            self.optimizer.zero_grad()
            loss.backward()

            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # ------------------------------------------------------------------
            # Logging accumulation
            # ------------------------------------------------------------------
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()

            mean_orth_loss += (
                loss_orth.item() if isinstance(loss_orth, torch.Tensor) else float(loss_orth)
            )
            mean_orth_loss_scaled += (
                (eff_orth_coef * loss_orth).item()
                if isinstance(loss_orth, torch.Tensor)
                else float(eff_orth_coef * loss_orth)
            )
            mean_cov_loss += (
                loss_cov.item() if isinstance(loss_cov, torch.Tensor) else float(loss_cov)
            )
            mean_tau_loss += (
                loss_tau.item() if isinstance(loss_tau, torch.Tensor) else float(loss_tau)
            )
            mean_gate_ent_loss += (
                loss_gate_ent.item()
                if isinstance(loss_gate_ent, torch.Tensor)
                else float(loss_gate_ent)
            )

            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()

            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        self._update_count += 1

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_orth_loss /= num_updates
        mean_orth_loss_scaled /= num_updates
        mean_cov_loss /= num_updates
        mean_tau_loss /= num_updates
        mean_gate_ent_loss /= num_updates

        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates

        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        self.storage.clear()

        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "orth_loss": mean_orth_loss,
            "orth_loss_scaled": mean_orth_loss_scaled,
            "cov_loss": mean_cov_loss,
            "tau_loss": mean_tau_loss,
            "gate_ent_loss": mean_gate_ent_loss,
        }

        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        # ------------------------------------------------------------------
        # Diagnostics
        # ------------------------------------------------------------------
        if hasattr(self.policy, "last_alpha") and self.policy.last_alpha is not None:
            alpha = self.policy.last_alpha
            loss_dict["mean_commitment"] = alpha.mean().item()
            loss_dict["commitment_std"] = alpha.std().item()
            loss_dict["commitment_min"] = alpha.min().item()
            loss_dict["commitment_max"] = alpha.max().item()

        if hasattr(self.policy, "last_q_t") and self.policy.last_q_t is not None:
            loss_dict["mean_q_norm"] = self.policy.last_q_t.norm(dim=-1).mean().item()

        if hasattr(self.policy, "last_z_acc") and self.policy.last_z_acc is not None:
            z_acc = self.policy.last_z_acc
            loss_dict["mean_z_acc_norm"] = z_acc.norm(dim=-1).mean().item()

        if hasattr(self.policy, "last_n_t") and self.policy.last_n_t is not None:
            loss_dict["mean_n_norm"] = self.policy.last_n_t.norm(dim=-1).mean().item()

        if hasattr(self.policy, "last_m_raw") and self.policy.last_m_raw is not None:
            loss_dict["mean_m_raw_norm"] = self.policy.last_m_raw.norm(dim=-1).mean().item()

        if hasattr(self.policy, "last_m_t") and self.policy.last_m_t is not None:
            loss_dict["mean_m_commit_norm"] = self.policy.last_m_t.norm(dim=-1).mean().item()

        # ‖m_commit - m_raw‖: how much commitment shifted the motor plan
        if (hasattr(self.policy, "last_m_t") and self.policy.last_m_t is not None
                and hasattr(self.policy, "last_m_raw") and self.policy.last_m_raw is not None):
            shift = (self.policy.last_m_t - self.policy.last_m_raw).norm(dim=-1)
            loss_dict["mean_commit_shift"] = shift.mean().item()

        if hasattr(self.policy, "w_beta"):
            beta = torch.sigmoid(self.policy.w_beta).item()
            loss_dict["beta"] = beta
            tau_hat = -self.policy.dt / torch.log(torch.tensor(max(1.0 - beta, 1e-8))).item()
            loss_dict["tau_hat"] = tau_hat

        if hasattr(self.policy, "w_temp"):
            temperature = torch.sigmoid(self.policy.w_temp).item() * 2.0 + 0.1
            loss_dict["gate_temperature"] = temperature

        return loss_dict