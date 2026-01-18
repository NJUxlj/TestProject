"""
GRPO (Generalized Reward Policy Optimization) Trainer Implementation

This module implements a trainer based on the GRPO algorithm, which is a
policy gradient method for reinforcement learning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class GRPOConfig:
    """Configuration for GRPO training"""
    learning_rate: float = 3e-4
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE parameter
    clip_epsilon: float = 0.2  # PPO clipping parameter
    entropy_coef: float = 0.01  # Entropy coefficient
    value_coef: float = 0.5  # Value function coefficient
    max_grad_norm: float = 0.5  # Gradient clipping
    batch_size: int = 64
    ppo_epochs: int = 4


class GRPOTrainer:
    """
    GRPO (Generalized Reward Policy Optimization) Trainer

    This trainer implements the GRPO algorithm which combines:
    - Policy gradient optimization
    - Generalized Advantage Estimation (GAE)
    - PPO-style clipping for stable training
    """

    def __init__(
        self,
        policy_net: nn.Module,
        value_net: nn.Module,
        config: GRPOConfig,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize GRPO Trainer

        Args:
            policy_net: Policy network
            value_net: Value network
            config: Training configuration
            device: Device to train on
        """
        self.policy_net = policy_net.to(device)
        self.value_net = value_net.to(device)
        self.config = config
        self.device = device

        # Optimizers
        self.policy_optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=config.learning_rate
        )
        self.value_optimizer = optim.Adam(
            self.value_net.parameters(),
            lr=config.learning_rate
        )

        # Training statistics
        self.episode_rewards: List[float] = []
        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []

    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        next_value: float,
        dones: List[bool]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE)

        Args:
            rewards: List of rewards
            values: List of value estimates
            next_value: Value estimate for next state
            dones: List of episode completion flags

        Returns:
            Tuple of (advantages, returns)
        """
        advantages = []
        gae = 0

        # Compute in reverse order
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value_t = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_value_t = values[t + 1]

            delta = rewards[t] + self.config.gamma * next_value_t * next_non_terminal - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * gae
            advantages.insert(0, gae)

        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)
        returns = advantages + torch.tensor(values, dtype=torch.float32).to(self.device)

        return advantages, returns

    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[int, float, torch.Tensor]:
        """
        Select an action using the current policy

        Args:
            state: Current state
            deterministic: Whether to use deterministic policy

        Returns:
            Tuple of (action, log_prob, action_prob)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action_probs = self.policy_net(state_tensor)
            dist = Categorical(action_probs)

            if deterministic:
                action = action_probs.argmax(dim=-1)
            else:
                action = dist.sample()

            log_prob = dist.log_prob(action)
            action_prob = action_probs[0, action].item()

        return action.item(), log_prob.item(), action_prob

    def update_policy(
        self,
        states: List[np.ndarray],
        actions: List[int],
        old_log_probs: List[float],
        advantages: torch.Tensor,
        returns: torch.Tensor
    ) -> Dict[str, float]:
        """
        Update policy using GRPO algorithm

        Args:
            states: List of states
            actions: List of actions taken
            old_log_probs: Old log probabilities
            advantages: Computed advantages
            returns: Computed returns

        Returns:
            Dictionary of training metrics
        """
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0
        total_value_loss = 0
        num_updates = 0

        for _ in range(self.config.ppo_epochs):
            # Compute current log probabilities and entropy
            action_probs = self.policy_net(states_tensor)
            dist = Categorical(action_probs)
            new_log_probs = dist.log_prob(actions_tensor)
            entropy = dist.entropy().mean()

            # Compute value estimates
            value_estimates = self.value_net(states_tensor).squeeze()

            # Compute PPO-style policy loss
            ratio = torch.exp(new_log_probs - old_log_probs_tensor)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon) * advantages

            policy_loss = -torch.min(surr1, surr2).mean() - self.config.entropy_coef * entropy

            # Compute value loss
            value_loss = nn.MSELoss()(value_estimates, returns)

            # Update policy
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.max_grad_norm)
            self.policy_optimizer.step()

            # Update value network
            self.value_optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.value_net.parameters(), self.config.max_grad_norm)
            self.value_optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_updates += 1

        metrics = {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'mean_advantage': advantages.mean().item(),
            'mean_return': returns.mean().item()
        }

        self.policy_losses.append(metrics['policy_loss'])
        self.value_losses.append(metrics['value_loss'])

        return metrics

    def train_step(
        self,
        states: List[np.ndarray],
        actions: List[int],
        rewards: List[float],
        dones: List[bool],
        old_log_probs: List[float],
        next_state: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Perform one training step

        Args:
            states: List of states
            actions: List of actions
            rewards: List of rewards
            dones: List of done flags
            old_log_probs: Old log probabilities
            next_state: Next state (optional)

        Returns:
            Dictionary of training metrics
        """
        # Compute value estimates
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        with torch.no_grad():
            values = self.value_net(states_tensor).squeeze().cpu().numpy().tolist()

        # Get next value
        if next_state is not None:
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                next_value = self.value_net(next_state_tensor).item()
        else:
            next_value = 0.0

        # Compute advantages and returns using GAE
        advantages, returns = self.compute_gae(rewards, values, next_value, dones)

        # Update policy
        metrics = self.update_policy(
            states, actions, old_log_probs, advantages, returns
        )

        # Track episode rewards
        self.episode_rewards.append(sum(rewards))

        return metrics

    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'value_net': self.value_net.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
            'config': self.config,
            'episode_rewards': self.episode_rewards,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.value_net.load_state_dict(checkpoint['value_net'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])
        self.episode_rewards = checkpoint['episode_rewards']
        self.policy_losses = checkpoint['policy_losses']
        self.value_losses = checkpoint['value_losses']

    def get_statistics(self) -> Dict[str, Any]:
        """Get training statistics"""
        return {
            'episode_rewards': self.episode_rewards,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
            'mean_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0,
            'mean_policy_loss': np.mean(self.policy_losses[-100:]) if self.policy_losses else 0.0,
            'mean_value_loss': np.mean(self.value_losses[-100:]) if self.value_losses else 0.0
        }
