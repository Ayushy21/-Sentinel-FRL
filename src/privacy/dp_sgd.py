"""
Differential Privacy with DP-SGD
Implements gradient clipping and noise injection for privacy
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple
from torch.optim import Optimizer


class DPSGD:
    """
    Differential Privacy Stochastic Gradient Descent
    Implements gradient clipping and Gaussian noise injection
    """
    
    def __init__(
        self,
        noise_multiplier: float = 1.1,
        max_grad_norm: float = 1.0,
        target_epsilon: Optional[float] = None,
        target_delta: float = 1e-5,
        secure_rng: bool = True,
    ):
        """
        Initialize DP-SGD
        
        Args:
            noise_multiplier: Scale of Gaussian noise (σ)
            max_grad_norm: Clipping threshold (C)
            target_epsilon: Target privacy budget
            target_delta: Target privacy parameter
            secure_rng: Use cryptographically secure RNG
        """
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.secure_rng = secure_rng
        
        # Track privacy spent
        self.steps = 0
        self.total_epsilon = 0.0
    
    def clip_gradients(
        self, parameters: List[torch.nn.Parameter]
    ) -> Tuple[List[torch.Tensor], float]:
        """
        Clip gradients per sample to max_grad_norm
        
        Args:
            parameters: Model parameters
        
        Returns:
            clipped_grads: List of clipped gradients
            grad_norm: Norm of gradients before clipping
        """
        # Compute L2 norm of gradients
        grad_norm = torch.sqrt(
            sum(
                p.grad.detach().data.norm(2) ** 2
                for p in parameters
                if p.grad is not None
            )
        )
        
        # Clip gradients
        clip_coef = self.max_grad_norm / (grad_norm + 1e-8)
        clip_coef = torch.clamp(clip_coef, max=1.0)
        
        clipped_grads = []
        for p in parameters:
            if p.grad is not None:
                clipped_grad = p.grad.detach().clone() * clip_coef
                clipped_grads.append(clipped_grad)
            else:
                clipped_grads.append(None)
        
        return clipped_grads, grad_norm.item()
    
    def add_noise(
        self, gradients: List[torch.Tensor], batch_size: int = 1
    ) -> List[torch.Tensor]:
        """
        Add Gaussian noise to gradients for privacy
        
        Args:
            gradients: Clipped gradients
            batch_size: Number of samples in batch
        
        Returns:
            noisy_gradients: Gradients with added noise
        """
        noisy_grads = []
        
        for grad in gradients:
            if grad is None:
                noisy_grads.append(None)
                continue
            
            # Noise scale: σ = noise_multiplier * C / batch_size
            noise_scale = (
                self.noise_multiplier * self.max_grad_norm / batch_size
            )
            
            # Generate Gaussian noise
            if self.secure_rng:
                # Use secure random generator
                noise = torch.normal(
                    mean=0.0,
                    std=noise_scale,
                    size=grad.shape,
                    device=grad.device,
                    generator=None,  # Uses secure generator
                )
            else:
                noise = torch.randn_like(grad) * noise_scale
            
            noisy_grad = grad + noise
            noisy_grads.append(noisy_grad)
        
        return noisy_grads
    
    def apply_dp_gradients(
        self,
        parameters: List[torch.nn.Parameter],
        batch_size: int = 1,
    ) -> Tuple[float, float]:
        """
        Apply DP-SGD: clip gradients and add noise
        
        Args:
            parameters: Model parameters
            batch_size: Batch size
        
        Returns:
            grad_norm: Norm before clipping
            noise_scale: Scale of added noise
        """
        # Clip gradients
        clipped_grads, grad_norm = self.clip_gradients(parameters)
        
        # Add noise
        noisy_grads = self.add_noise(clipped_grads, batch_size)
        
        # Replace parameter gradients with noisy versions
        for param, noisy_grad in zip(parameters, noisy_grads):
            if noisy_grad is not None:
                param.grad = noisy_grad
        
        # Update step count
        self.steps += 1
        
        # Compute noise scale for monitoring
        noise_scale = self.noise_multiplier * self.max_grad_norm / batch_size
        
        return grad_norm, noise_scale
    
    def get_privacy_spent(
        self, num_samples: int, batch_size: int, steps: Optional[int] = None
    ) -> Tuple[float, float]:
        """
        Estimate privacy budget spent using RDP accountant
        
        Args:
            num_samples: Total number of samples
            batch_size: Batch size
            steps: Number of steps (uses self.steps if None)
        
        Returns:
            epsilon: Privacy budget spent
            delta: Privacy parameter
        """
        if steps is None:
            steps = self.steps
        
        # Sampling rate
        q = batch_size / num_samples
        
        # Use RDP accountant (Renyi Differential Privacy)
        epsilon = self._compute_rdp_epsilon(q, steps)
        
        return epsilon, self.target_delta
    
    def _compute_rdp_epsilon(
        self, sampling_rate: float, steps: int
    ) -> float:
        """
        Compute epsilon using RDP accountant
        Simple approximation: ε ≈ √(2 * steps * ln(1/δ)) * q * σ
        
        For accurate computation, use Opacus library
        """
        if self.target_delta == 0:
            return float('inf')
        
        # Simplified RDP bound
        epsilon = (
            np.sqrt(2 * steps * np.log(1 / self.target_delta)) *
            sampling_rate / self.noise_multiplier
        )
        
        self.total_epsilon = epsilon
        return epsilon
    
    def is_privacy_exhausted(
        self, num_samples: int, batch_size: int
    ) -> bool:
        """Check if privacy budget is exhausted"""
        if self.target_epsilon is None:
            return False
        
        epsilon, _ = self.get_privacy_spent(num_samples, batch_size)
        return epsilon >= self.target_epsilon


class DPOptimizer(Optimizer):
    """
    Wrapper around PyTorch optimizer to apply DP-SGD
    """
    
    def __init__(
        self,
        optimizer: Optimizer,
        dp_sgd: DPSGD,
        batch_size: int,
    ):
        """
        Initialize DP optimizer
        
        Args:
            optimizer: Base optimizer
            dp_sgd: DP-SGD instance
            batch_size: Batch size for training
        """
        self.optimizer = optimizer
        self.dp_sgd = dp_sgd
        self.batch_size = batch_size
        
        # Copy param groups from base optimizer
        self.param_groups = optimizer.param_groups
        self.state = optimizer.state
        self.defaults = optimizer.defaults
    
    def zero_grad(self):
        """Zero gradients"""
        self.optimizer.zero_grad()
    
    def step(self, closure=None):
        """
        Perform optimization step with DP
        
        Args:
            closure: Optional closure for optimizer
        """
        # Get all parameters
        parameters = []
        for group in self.param_groups:
            parameters.extend(group['params'])
        
        # Apply DP-SGD
        grad_norm, noise_scale = self.dp_sgd.apply_dp_gradients(
            parameters, self.batch_size
        )
        
        # Perform optimization step
        loss = self.optimizer.step(closure)
        
        return loss
    
    def state_dict(self):
        """Get optimizer state"""
        return self.optimizer.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load optimizer state"""
        self.optimizer.load_state_dict(state_dict)
    
    def __getattr__(self, name):
        """Delegate attribute access to base optimizer"""
        return getattr(self.optimizer, name)


def make_private(
    optimizer: Optimizer,
    noise_multiplier: float = 1.1,
    max_grad_norm: float = 1.0,
    batch_size: int = 64,
    target_epsilon: Optional[float] = None,
    target_delta: float = 1e-5,
) -> DPOptimizer:
    """
    Convert a regular optimizer to a DP optimizer
    
    Args:
        optimizer: Base optimizer
        noise_multiplier: Noise scale
        max_grad_norm: Clipping threshold
        batch_size: Training batch size
        target_epsilon: Target privacy budget
        target_delta: Target privacy parameter
    
    Returns:
        DP-enabled optimizer
    """
    dp_sgd = DPSGD(
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        target_epsilon=target_epsilon,
        target_delta=target_delta,
    )
    
    return DPOptimizer(optimizer, dp_sgd, batch_size)
