"""
Privacy Accountant
Tracks and computes privacy budget (ε, δ) using various accounting methods
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class PrivacyBudget:
    """Privacy budget dataclass"""
    epsilon: float
    delta: float
    steps: int
    composition_method: str


class PrivacyAccountant:
    """
    Privacy accountant for tracking and computing privacy guarantees
    Supports multiple accounting methods: RDP, GLW, PRV
    """
    
    def __init__(
        self,
        method: str = "rdp",
        target_epsilon: Optional[float] = None,
        target_delta: float = 1e-5,
    ):
        """
        Initialize privacy accountant
        
        Args:
            method: Accounting method ('rdp', 'glw', 'prv')
            target_epsilon: Target privacy budget
            target_delta: Target delta parameter
        """
        self.method = method.lower()
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        
        # Track privacy per site (for federated learning)
        self.site_budgets: Dict[str, List[PrivacyBudget]] = defaultdict(list)
        self.global_steps = 0
    
    def compute_epsilon(
        self,
        noise_multiplier: float,
        sampling_rate: float,
        steps: int,
        delta: Optional[float] = None,
    ) -> float:
        """
        Compute epsilon for given parameters
        
        Args:
            noise_multiplier: Noise scale (σ)
            sampling_rate: Batch size / dataset size (q)
            steps: Number of optimization steps
            delta: Delta parameter (uses target_delta if None)
        
        Returns:
            epsilon: Privacy budget
        """
        if delta is None:
            delta = self.target_delta
        
        if self.method == "rdp":
            return self._compute_rdp_epsilon(
                noise_multiplier, sampling_rate, steps, delta
            )
        elif self.method == "glw":
            return self._compute_glw_epsilon(
                noise_multiplier, sampling_rate, steps, delta
            )
        elif self.method == "prv":
            return self._compute_prv_epsilon(
                noise_multiplier, sampling_rate, steps, delta
            )
        else:
            raise ValueError(f"Unknown accounting method: {self.method}")
    
    def _compute_rdp_epsilon(
        self,
        noise_multiplier: float,
        sampling_rate: float,
        steps: int,
        delta: float,
    ) -> float:
        """
        Compute epsilon using Renyi Differential Privacy (RDP) accountant
        
        Based on: "Rényi Differential Privacy" (Mironov, 2017)
        
        RDP guarantee: 
        α-RDP with parameter ρ = q² / (2σ²) where q = sampling rate, σ = noise scale
        Convert to (ε,δ)-DP: ε = ρ + log(1/δ) / (α - 1)
        """
        if delta <= 0 or delta >= 1:
            return float('inf')
        
        # Orders of Renyi divergence to compute
        orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
        
        rdp = []
        for alpha in orders:
            if alpha <= 1:
                continue
            
            # RDP at order alpha for Gaussian mechanism
            # ρ(α) = α * q² / (2σ²)
            rdp_alpha = alpha * (sampling_rate ** 2) / (2 * (noise_multiplier ** 2))
            
            # Composition: total RDP = steps * single-step RDP
            rdp_total = steps * rdp_alpha
            
            # Convert RDP to (ε, δ)-DP
            # ε = ρ + log(1/δ) / (α - 1)
            eps = rdp_total + np.log(1 / delta) / (alpha - 1)
            
            rdp.append(eps)
        
        # Return minimum epsilon over all orders
        return min(rdp)
    
    def _compute_glw_epsilon(
        self,
        noise_multiplier: float,
        sampling_rate: float,
        steps: int,
        delta: float,
    ) -> float:
        """
        Compute epsilon using Gaussian mechanism bound (GLW)
        
        Based on: "Concentrated Differential Privacy" (Bun & Steinke, 2016)
        
        Simpler but potentially looser bound than RDP
        """
        if delta <= 0 or delta >= 1:
            return float('inf')
        
        # For Gaussian mechanism with noise σ and sensitivity Δ=1
        # ε ≈ √(2 * T * ln(1/δ)) * q / σ
        epsilon = (
            np.sqrt(2 * steps * np.log(1 / delta)) *
            sampling_rate / noise_multiplier
        )
        
        return epsilon
    
    def _compute_prv_epsilon(
        self,
        noise_multiplier: float,
        sampling_rate: float,
        steps: int,
        delta: float,
    ) -> float:
        """
        Compute epsilon using Privacy Random Variable (PRV) accountant
        
        Most accurate but more complex. Using simplified approximation here.
        For production, use library like Opacus.
        """
        # Fallback to RDP for now
        return self._compute_rdp_epsilon(
            noise_multiplier, sampling_rate, steps, delta
        )
    
    def track_privacy(
        self,
        site_id: str,
        noise_multiplier: float,
        sampling_rate: float,
        steps: int = 1,
    ):
        """
        Track privacy consumption for a specific site
        
        Args:
            site_id: Identifier for the site/client
            noise_multiplier: Noise scale used
            sampling_rate: Sampling rate used
            steps: Number of steps taken
        """
        epsilon = self.compute_epsilon(
            noise_multiplier, sampling_rate, steps
        )
        
        budget = PrivacyBudget(
            epsilon=epsilon,
            delta=self.target_delta,
            steps=steps,
            composition_method=self.method,
        )
        
        self.site_budgets[site_id].append(budget)
        self.global_steps += steps
    
    def get_site_budget(self, site_id: str) -> Tuple[float, float]:
        """
        Get total privacy budget spent by a site
        
        Args:
            site_id: Site identifier
        
        Returns:
            total_epsilon: Total epsilon spent
            delta: Delta parameter
        """
        if site_id not in self.site_budgets:
            return 0.0, self.target_delta
        
        # Sum epsilon values (basic composition)
        total_epsilon = sum(
            budget.epsilon for budget in self.site_budgets[site_id]
        )
        
        return total_epsilon, self.target_delta
    
    def get_global_budget(self) -> Tuple[float, float]:
        """
        Get global privacy budget (worst-case across all sites)
        
        Returns:
            max_epsilon: Maximum epsilon across sites
            delta: Delta parameter
        """
        if not self.site_budgets:
            return 0.0, self.target_delta
        
        # Take maximum epsilon across all sites
        max_epsilon = 0.0
        for site_id in self.site_budgets:
            epsilon, _ = self.get_site_budget(site_id)
            max_epsilon = max(max_epsilon, epsilon)
        
        return max_epsilon, self.target_delta
    
    def is_budget_exhausted(self, site_id: Optional[str] = None) -> bool:
        """
        Check if privacy budget is exhausted
        
        Args:
            site_id: Check specific site (None = check global)
        
        Returns:
            True if budget exhausted
        """
        if self.target_epsilon is None:
            return False
        
        if site_id is None:
            epsilon, _ = self.get_global_budget()
        else:
            epsilon, _ = self.get_site_budget(site_id)
        
        return epsilon >= self.target_epsilon
    
    def get_remaining_budget(
        self, site_id: Optional[str] = None
    ) -> Optional[float]:
        """
        Get remaining privacy budget
        
        Args:
            site_id: Specific site (None = global)
        
        Returns:
            Remaining epsilon (None if no target)
        """
        if self.target_epsilon is None:
            return None
        
        if site_id is None:
            epsilon, _ = self.get_global_budget()
        else:
            epsilon, _ = self.get_site_budget(site_id)
        
        return max(0.0, self.target_epsilon - epsilon)
    
    def get_privacy_report(self) -> Dict:
        """
        Generate comprehensive privacy report
        
        Returns:
            Dictionary with privacy statistics
        """
        report = {
            "method": self.method,
            "target_epsilon": self.target_epsilon,
            "target_delta": self.target_delta,
            "global_steps": self.global_steps,
            "sites": {},
        }
        
        for site_id in self.site_budgets:
            epsilon, delta = self.get_site_budget(site_id)
            report["sites"][site_id] = {
                "epsilon": epsilon,
                "delta": delta,
                "num_updates": len(self.site_budgets[site_id]),
                "exhausted": self.is_budget_exhausted(site_id),
            }
        
        global_epsilon, global_delta = self.get_global_budget()
        report["global"] = {
            "epsilon": global_epsilon,
            "delta": global_delta,
            "exhausted": self.is_budget_exhausted(),
        }
        
        return report
    
    def reset(self, site_id: Optional[str] = None):
        """
        Reset privacy tracking
        
        Args:
            site_id: Reset specific site (None = reset all)
        """
        if site_id is None:
            self.site_budgets.clear()
            self.global_steps = 0
        elif site_id in self.site_budgets:
            self.site_budgets[site_id].clear()


def estimate_noise_multiplier(
    target_epsilon: float,
    target_delta: float,
    sampling_rate: float,
    steps: int,
    method: str = "rdp",
) -> float:
    """
    Estimate required noise multiplier to achieve target privacy budget
    
    Args:
        target_epsilon: Desired epsilon
        target_delta: Desired delta
        sampling_rate: Batch size / dataset size
        steps: Number of training steps
        method: Accounting method
    
    Returns:
        noise_multiplier: Required noise scale
    """
    # Binary search for noise multiplier
    accountant = PrivacyAccountant(method=method, target_delta=target_delta)
    
    low, high = 0.1, 10.0
    tolerance = 0.01
    
    for _ in range(100):  # Max iterations
        mid = (low + high) / 2
        epsilon = accountant.compute_epsilon(mid, sampling_rate, steps, target_delta)
        
        if abs(epsilon - target_epsilon) < tolerance:
            return mid
        elif epsilon > target_epsilon:
            low = mid
        else:
            high = mid
    
    return (low + high) / 2
