"""Central configuration for every simulation in this package.

All numeric defaults follow Section V-A of the paper ("Simulation Parameters")
and Tables I/II / Section III of the paper wherever the paper states them.
Anything the paper does NOT state (marked "ASSUMPTION") is a documented choice.

Two presets are provided:
  * "paper": the sizes quoted in the paper (heavy: the C-EST CNN has ~28 M weights).
  * "quick": a scaled-down variant for smoke tests / CPU-only machines.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class SimConfig:

    M: int = 4           
    N: int = 30         
    K: int = 3            

    #  channel model
    d_over_lambda: float = 0.5                 
    theta_sense: float = -2 * math.pi / 3     
    angle_dep: float = math.pi / 3           
    angle_arr: float = math.pi / 3            
    rician_K_H: float = 10.0                
    rician_K_b: float = 0.0                  
    pl_ref_db: float = -30.0                 
    pl_exp: Tuple[float, float, float] = (3.0, 2.3, 2.0)      
    dist_m: Tuple[float, float, float] = (140.0, 50.0, 2.0)  
    ref_dist_m: float = 1.0
    tx_power_dbm: float = 20.0                 # BS transmit power


    Q: int = 1000                              # channel realisations per SNR 
    X: int = 10                                # noisy copies per realisation 
    train_snr_db: Tuple[float, ...] = (10.0, 15.0, 20.0)       # SNR = 10:5:20 dB
    test_snr_db: Tuple[float, ...] = (-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0,
                                      7.5, 10.0, 12.5, 15.0, 17.5, 20.0)  
    val_fraction: float = 0.1                 
    test_samples: int = 500                   


    elm_hidden_S: int = 200                   # S-ELM hidden neurons
    elm_hidden_C: int = 900                    # C-ELM hidden neurons
    elm_weight_scale: float = 1.0             
    elm_ridge: float = 0.0                     

    est_hidden_S: int = 100                   
    cnn_filters: int = 132                    
    cnn_kernel: int = 4                       
    cnn_stride: int = 1                       
    cnn_ff: int = 900                        
    lr: float = 2e-4                        
    batch_size: int = 200
    patience: int = 5                        
    max_epochs: int = 200                     


    sweep_snr_db: Tuple[float, ...] = (-5.0, 10.0)            
    hidden_grid: Tuple[int, ...] = (25, 50, 100, 200, 300, 400, 600, 900, 1200) 
    M_grid: Tuple[int, ...] = (4, 8, 12, 16)                 
    N_grid: Tuple[int, ...] = (30, 60, 90)                    


    ref_fc_hidden_sensing: Optional[Tuple[int, ...]] = None
    ref_fc_hidden_comm: Optional[Tuple[int, ...]] = None

    seed: int = 0


    @property
    def P(self) -> int:
        """Pilot time slots per sub-frame (paper: P = M)."""
        return self.M

    @property
    def C(self) -> int:
        """Number of sub-frames (paper: C = N)."""
        return self.N

    @property
    def tx_power_w(self) -> float:
        return 10 ** ((self.tx_power_dbm - 30) / 10)

    def replace(self, **kw) -> "SimConfig":
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)



PRESETS = {
    "paper": {},
    "quick": dict(
        Q=500, X=5, test_samples=200,
        cnn_filters=8, cnn_stride=4, cnn_ff=128, max_epochs=100,
        hidden_grid=(25, 50, 100, 200, 400), M_grid=(4, 8), N_grid=(30, 60),
    ),
}


def make_config(preset: str = "paper", **overrides) -> SimConfig:
    """Build a SimConfig from a named preset plus optional keyword overrides."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    return SimConfig(**{**PRESETS[preset], **overrides})
