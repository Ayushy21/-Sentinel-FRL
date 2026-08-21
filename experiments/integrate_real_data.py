"""
Integration Script for Real Network Traffic Datasets
Shows how to use real datasets (CICIDS2017, UNSW-NB15, etc.) with the existing framework
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging

# Example: How to integrate CICIDS2017 dataset
# Dataset: https://www.kaggle.com/datasets/cicdataset/cicids2017

class RealTrafficDataLoader:
    """
    Loads and preprocesses real network traffic datasets
    Converts them to format compatible with GatewayAnomalyEnv
    """
    
    def __init__(self, dataset_path: str, dataset_type: str = "cicids2017"):
        """
        Initialize data loader
        
        Args:
            dataset_path: Path to dataset CSV file
            dataset_type: Type of dataset ('cicids2017', 'unsw-nb15', 'nsl-kdd')
        """
        self.dataset_path = Path(dataset_path)
        self.dataset_type = dataset_type
        self.df = None
        self.feature_columns = []
        self.label_column = None
        
        logging.info(f"Loading {dataset_type} dataset from {dataset_path}")
    
    def load_cicids2017(self) -> pd.DataFrame:
        """
        Load CICIDS2017 dataset
        
        Dataset structure:
        - 78 features (flow statistics)
        - 1 label column ('Label')
        - Labels: BENIGN, DoS, DDoS, PortScan, etc.
        """
        # Load CSV
        self.df = pd.read_csv(self.dataset_path)
        
        # Clean column names
        self.df.columns = self.df.columns.str.strip()
        
        # Identify label column
        self.label_column = 'Label' if 'Label' in self.df.columns else ' Label'
        
        # Get feature columns (all except label)
        self.feature_columns = [col for col in self.df.columns 
                               if col not in [self.label_column, 'Timestamp']]
        
        # Handle missing values
        self.df = self.df.replace([np.inf, -np.inf], np.nan)
        self.df = self.df.fillna(0)
        
        # Encode labels (BENIGN=0, Attack=1)
        self.df['is_attack'] = (self.df[self.label_column] != 'BENIGN').astype(int)
        
        logging.info(f"Loaded {len(self.df)} samples")
        logging.info(f"Attack samples: {self.df['is_attack'].sum()}")
        logging.info(f"Benign samples: {(1 - self.df['is_attack']).sum()}")
        
        return self.df
    
    def load_unsw_nb15(self) -> pd.DataFrame:
        """Load UNSW-NB15 dataset"""
        self.df = pd.read_csv(self.dataset_path)
        self.label_column = 'attack_cat'  # Or 'label' for binary
        self.feature_columns = [col for col in self.df.columns 
                               if col not in [self.label_column, 'id']]
        
        # Binary classification
        self.df['is_attack'] = (self.df['label'] == 1).astype(int) if 'label' in self.df.columns else 0
        
        return self.df
    
    def extract_features(self, sample_idx: int) -> Dict[str, float]:
        """
        Extract features from dataset sample and map to environment state
        
        Maps dataset features to our environment's expected features:
        - flow_count
        - packet_rate
        - byte_rate
        - avg_packet_size
        - flow_duration
        - port_diversity
        - ip_diversity
        """
        row = self.df.iloc[sample_idx]
        
        if self.dataset_type == "cicids2017":
            # Map CICIDS2017 features to our environment
            features = {
                'flow_count': 1,  # Each row is one flow
                'packet_rate': row.get('Flow Packets/s', 0),
                'byte_rate': row.get('Flow Bytes/s', 0),
                'avg_packet_size': row.get('Average Packet Size', 0),
                'flow_duration': row.get('Flow Duration', 0),
                'port_diversity': self._estimate_port_diversity(row),
                'ip_diversity': self._estimate_ip_diversity(row),
                'is_attack': row.get('is_attack', 0),
                'attack_type': row.get(self.label_column, 'BENIGN'),
            }
        
        return features
    
    def _estimate_port_diversity(self, row: pd.Series) -> float:
        """Estimate port diversity from available features"""
        # Use destination port as proxy
        dst_port = row.get('Destination Port', 0)
        return min(dst_port / 65535.0, 1.0) if dst_port > 0 else 0.0
    
    def _estimate_ip_diversity(self, row: pd.Series) -> float:
        """Estimate IP diversity from available features"""
        # Use flow characteristics as proxy
        fwd_packets = row.get('Total Fwd Packets', 0)
        bwd_packets = row.get('Total Backward Packets', 0)
        return min((fwd_packets + bwd_packets) / 1000.0, 1.0)
    
    def get_batch(self, batch_size: int = 100) -> List[Dict]:
        """Get batch of samples for replay buffer"""
        # Randomly sample from dataset
        indices = np.random.choice(len(self.df), size=batch_size, replace=False)
        
        batch = []
        for idx in indices:
            features = self.extract_features(idx)
            batch.append(features)
        
        return batch
    
    def split_by_site(self, num_sites: int = 5) -> Dict[int, pd.DataFrame]:
        """
        Split dataset into different "sites" for federated learning
        Each site gets different distribution of traffic
        """
        site_data = {}
        
        # Strategy 1: Random split
        shuffled = self.df.sample(frac=1.0)
        split_size = len(shuffled) // num_sites
        
        for site_id in range(num_sites):
            start_idx = site_id * split_size
            end_idx = start_idx + split_size if site_id < num_sites - 1 else len(shuffled)
            site_data[site_id] = shuffled.iloc[start_idx:end_idx].copy()
        
        # Strategy 2: Non-IID split (more realistic)
        # Each site gets different attack types
        if self.dataset_type == "cicids2017":
            attack_types = self.df[self.label_column].unique()
            for site_id in range(num_sites):
                # Assign specific attack types to each site
                if site_id < len(attack_types) - 1:
                    assigned_attacks = [attack_types[site_id]]
                    site_subset = self.df[self.df[self.label_column].isin(assigned_attacks)]
                else:
                    # Last site gets mix
                    site_subset = self.df
                
                site_data[site_id] = site_subset.sample(frac=0.2).copy()
        
        logging.info(f"Split data into {num_sites} sites")
        for site_id, data in site_data.items():
            logging.info(f"  Site {site_id}: {len(data)} samples, "
                        f"{data['is_attack'].sum()} attacks")
        
        return site_data


class ReplayBufferFromDataset:
    """
    Replay buffer that uses real dataset instead of simulated data
    Compatible with existing RL agents
    """
    
    def __init__(self, data_loader: RealTrafficDataLoader, buffer_size: int = 10000):
        self.data_loader = data_loader
        self.buffer_size = buffer_size
        self.buffer = []
    
    def populate_from_dataset(self, num_samples: int = 1000):
        """Populate buffer with samples from dataset"""
        batch = self.data_loader.get_batch(num_samples)
        
        for sample in batch:
            # Convert to RL transition format
            state = self._features_to_state(sample)
            action = self._simulate_action()  # Or use recorded action
            reward = self._compute_reward(sample, action)
            next_state = state  # Simplified
            done = False
            
            transition = (state, action, reward, next_state, done)
            self.buffer.append(transition)
            
            if len(self.buffer) > self.buffer_size:
                self.buffer.pop(0)
    
    def _features_to_state(self, features: Dict) -> np.ndarray:
        """Convert dataset features to environment state vector"""
        state = np.array([
            features.get('flow_count', 0),
            features.get('packet_rate', 0),
            features.get('byte_rate', 0),
            features.get('avg_packet_size', 0),
            features.get('flow_duration', 0),
            features.get('port_diversity', 0),
            features.get('ip_diversity', 0),
            0, 0, 0, 0, 0, 0, 0, 0  # Placeholders for queue and action history
        ], dtype=np.float32)
        
        # Normalize
        state = np.clip(state / 1000.0, -10, 10)
        
        return state
    
    def _simulate_action(self) -> int:
        """Simulate action (since dataset doesn't have actions)"""
        return np.random.randint(0, 5)
    
    def _compute_reward(self, features: Dict, action: int) -> float:
        """Compute reward based on action and whether it was attack"""
        is_attack = features.get('is_attack', 0)
        
        # Reward for correct action
        if is_attack and action >= 3:  # Block action
            reward = 10.0
        elif is_attack and action < 3:  # Failed to block
            reward = -20.0
        elif not is_attack and action < 3:  # Correctly allowed
            reward = 5.0
        else:  # False positive
            reward = -10.0
        
        return reward
    
    def sample(self, batch_size: int) -> Tuple:
        """Sample batch from buffer"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])
        
        return states, actions, rewards, next_states, dones


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def example_usage():
    """Example of how to use real dataset with the project"""
    
    # Step 1: Download CICIDS2017 from Kaggle
    # https://www.kaggle.com/datasets/cicdataset/cicids2017
    # Place CSV in data/cicids2017/
    
    dataset_path = "data/cicids2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    
    # Step 2: Load dataset
    loader = RealTrafficDataLoader(dataset_path, dataset_type="cicids2017")
    df = loader.load_cicids2017()
    
    print(f"Dataset loaded: {len(df)} samples")
    print(f"\nAttack distribution:")
    print(df['Label'].value_counts())
    
    # Step 3: Split into sites (for federated learning)
    site_data = loader.split_by_site(num_sites=5)
    
    # Step 4: Create replay buffer from dataset
    replay_buffer = ReplayBufferFromDataset(loader, buffer_size=10000)
    replay_buffer.populate_from_dataset(num_samples=1000)
    
    print(f"\nReplay buffer populated: {len(replay_buffer.buffer)} transitions")
    
    # Step 5: Sample batch for training
    batch = replay_buffer.sample(batch_size=64)
    states, actions, rewards, next_states, dones = batch
    
    print(f"\nSampled batch:")
    print(f"  States shape: {states.shape}")
    print(f"  Actions shape: {actions.shape}")
    print(f"  Rewards mean: {rewards.mean():.2f}")
    
    # Step 6: Use with existing agents
    # You can now train PPO/A2C agents using this replay buffer
    # instead of simulated data
    
    print("\n✓ Ready to integrate with existing RL agents!")


def integrate_with_training():
    """
    Shows how to modify train_federated.py to use real data
    """
    
    print("""
    To integrate real data into training:
    
    1. Modify experiments/train_federated.py:
    
    from experiments.integrate_real_data import RealTrafficDataLoader, ReplayBufferFromDataset
    
    # In create_clients function:
    for site_id in range(num_sites):
        # Load real data for this site
        loader = RealTrafficDataLoader(f"data/site_{site_id}.csv")
        loader.load_cicids2017()
        
        # Create replay buffer
        replay_buffer = ReplayBufferFromDataset(loader)
        replay_buffer.populate_from_dataset()
        
        # Create client with real data
        client = FederatedClient(
            client_id=site_id,
            agent=agent,
            replay_buffer=replay_buffer,  # Use real data
            # ... other params
        )
    
    2. Benefits:
       - Train on real attack patterns
       - More realistic evaluation
       - Better generalization
    
    3. Challenges:
       - Need to preprocess dataset
       - May need more training time
       - Need to handle imbalanced data
    """)


if __name__ == "__main__":
    print("=" * 80)
    print("Real Dataset Integration Example")
    print("=" * 80)
    
    # Check if dataset exists
    dataset_path = Path("data/cicids2017/")
    
    if not dataset_path.exists():
        print("\n⚠️  Dataset not found!")
        print("\nTo use this script:")
        print("1. Download CICIDS2017 from: https://www.kaggle.com/datasets/cicdataset/cicids2017")
        print("2. Extract CSV files to: data/cicids2017/")
        print("3. Run this script again")
        print("\n" + "=" * 80)
        integrate_with_training()
    else:
        print("\n✓ Dataset directory found!")
        print("\nRunning example...")
        example_usage()
