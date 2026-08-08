"""Optional remote-model hook interface for offline saved observations."""
from __future__ import annotations
import numpy as np
def ablate(front,wrist):
    return {"normal":(front,wrist),"front_zero":(np.zeros_like(front),wrist),"wrist_zero":(front,np.zeros_like(wrist)),"front_only":(front,np.zeros_like(wrist)),"wrist_only":(np.zeros_like(front),wrist)}
def action_difference(reference,candidate):
    a=np.asarray(reference,float);b=np.asarray(candidate,float);den=np.linalg.norm(a)*np.linalg.norm(b)
    return {"mae":float(np.mean(np.abs(a-b))),"mse":float(np.mean((a-b)**2)),"cosine":float(np.sum(a*b)/den) if den else 0.,"gripper_disagreement":float(np.sign(a.reshape(-1,7)[:,6])!=np.sign(b.reshape(-1,7)[:,6]).mean())}
