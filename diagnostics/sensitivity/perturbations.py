from __future__ import annotations
import numpy as np
def variants(image: np.ndarray) -> dict[str,np.ndarray]:
    x=np.asarray(image);rng=np.random.default_rng(0)
    return {"normal":x,"brightness_minus":np.clip(x*.9,0,1),"brightness_plus":np.clip(x*1.1,0,1),"contrast_minus":np.clip((x-.5)*.9+.5,0,1),"contrast_plus":np.clip((x-.5)*1.1+.5,0,1),"gaussian_noise":np.clip(x+rng.normal(0,.01,x.shape),0,1),"shift_x_2":np.roll(x,2,axis=-1)}
