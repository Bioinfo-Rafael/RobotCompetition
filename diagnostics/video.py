"""Best-effort overlay video generation; recording still succeeds without imageio."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np

def render_overlay_video(arrays: dict[str,np.ndarray], events: list[dict[str,Any]], output: str|Path) -> bool:
    front=np.asarray(arrays.get("front",[])); wrist=np.asarray(arrays.get("wrist",[])); actions=np.asarray(arrays.get("actions",[]));
    if not len(front) or not len(actions): return False
    try:
        import imageio.v2 as imageio
        from PIL import Image,ImageDraw
    except ImportError: return False
    event_map={int(x.get("step",-1)):x.get("type","") for x in events}; output=Path(output)
    with imageio.get_writer(output,fps=10,codec="libx264") as writer:
        for i,frame in enumerate(front):
            right=wrist[i] if i<len(wrist) else np.zeros_like(frame); canvas=np.concatenate([frame,right],axis=1)
            im=Image.fromarray(canvas);draw=ImageDraw.Draw(im);a=actions[i];text=f"step={i} action={np.array2string(a,precision=2)} |trans|={np.linalg.norm(a[:3]):.3f} |rot|={np.linalg.norm(a[3:6]):.3f}"
            if i in event_map:text+=f" EVENT={event_map[i]}"
            draw.rectangle((0,0,min(canvas.shape[1],1100),20),fill=(0,0,0));draw.text((3,3),text,fill=(255,255,255));writer.append_data(np.asarray(im))
    return True
