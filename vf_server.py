# video_features/vf_server.py
import sys
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ========== PATH & PYTHONPATH ==========
VF_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(VF_ROOT))

# ========== IMPORT EXTRACTORS TỪ REPO ==========
from models.i3d.extract_i3d import ExtractI3D  # type: ignore
from models.vggish.extract_vggish import ExtractVGGish  # type: ignore

# ========== GLOBAL EXTRACTORS ==========
I3D_EXTRACTOR: Optional[ExtractI3D] = None
VGGISH_EXTRACTOR: Optional[ExtractVGGish] = None

# Nơi lưu các file .npy
CACHE_DIR = VF_ROOT / "cache_features"
TMP_DIR = VF_ROOT / "tmp_vf"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)


# ========== SCHEMAS ==========
class ExtractRequest(BaseModel):
    video_id: str
    video_path: str  # absolute hoặc relative đều được


class ExtractResponse(BaseModel):
    video_id: str
    rgb_features_path: Optional[str] = None
    flow_features_path: Optional[str] = None
    vggish_features_path: Optional[str] = None
    duration: Optional[float] = None


# ========== FASTAPI APP ==========
vf_app = FastAPI(title="Video Feature API (I3D + VGGish)")


def _make_args_base() -> object:
    """Tạo object args giống argparse.Namespace."""

    class Args:
        pass

    return Args()


@vf_app.on_event("startup")
def load_models():
    """Preload I3D và VGGish khi server start."""
    global I3D_EXTRACTOR, VGGISH_EXTRACTOR

    print("[VF] ====== INIT VIDEO_FEATURES EXTRACTORS ======")

    # ---------- I3D ----------
    try:
        args_i3d = _make_args_base()
        args_i3d.feature_type = "i3d"
        args_i3d.on_extraction = "print"
        args_i3d.tmp_path = str(TMP_DIR)
        args_i3d.output_path = str(CACHE_DIR)
        args_i3d.keep_tmp_files = False
        args_i3d.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # tham số riêng cho I3D
        args_i3d.streams = None  # None => ['rgb', 'flow']
        args_i3d.flow_type = "raft"
        args_i3d.extraction_fps = 25
        args_i3d.step_size = None
        args_i3d.stack_size = None
        args_i3d.show_pred = False

        print(f"[VF] Loading I3D extractor on device={args_i3d.device} ...")
        I3D_EXTRACTOR = ExtractI3D(args_i3d)
        print("[VF] I3D extractor loaded ✓")
    except Exception as e:
        import traceback

        print("[VF][ERROR] Không load được I3D extractor:")
        traceback.print_exc()
        I3D_EXTRACTOR = None

    # ---------- VGGish ----------
    try:
        args_vgg = _make_args_base()
        args_vgg.feature_type = "vggish"
        args_vgg.on_extraction = "print"
        args_vgg.tmp_path = str(TMP_DIR)
        args_vgg.output_path = str(CACHE_DIR)
        args_vgg.keep_tmp_files = False
        args_vgg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        args_vgg.show_pred = False  # rất quan trọng

        print(f"[VF] Loading VGGish extractor on device={args_vgg.device} ...")
        VGGISH_EXTRACTOR = ExtractVGGish(args_vgg)
        print("[VF] VGGish extractor loaded ✓")
    except Exception as e:
        import traceback

        print("[VF][ERROR] Không load được VGGish extractor:")
        traceback.print_exc()
        VGGISH_EXTRACTOR = None

    print("[VF] ====== INIT DONE ======")


# ========== HEALTH CHECK ==========
@vf_app.get("/health")
def health():
    return {
        "i3d": "ready" if I3D_EXTRACTOR is not None else "not_ready",
        "vggish": "ready" if VGGISH_EXTRACTOR is not None else "not_ready",
    }


# ========== EXTRACT API ==========
@vf_app.post("/extract", response_model=ExtractResponse)
def extract_api(req: ExtractRequest):
    global I3D_EXTRACTOR, VGGISH_EXTRACTOR

    # kiểm tra model
    if I3D_EXTRACTOR is None:
        raise HTTPException(
            status_code=500,
            detail="I3D_EXTRACTOR chưa sẵn sàng (xem /health, kiểm tra log).",
        )

    video_path = req.video_path
    video_path = str(Path(video_path))  # chuẩn hoá một chút

    # kiểm tra file video tồn tại
    if not Path(video_path).is_file():
        raise HTTPException(
            status_code=400,
            detail=f"Video path không tồn tại: {video_path}",
        )

    try:
        # ----- 1) I3D -----
        print(f"[VF] Extracting I3D features cho video_id={req.video_id} ...")
        feats_i3d: Dict[str, np.ndarray] = I3D_EXTRACTOR.extract(video_path)

        rgb = feats_i3d.get("rgb")
        flow = feats_i3d.get("flow")
        fps = float(feats_i3d.get("fps", 25.0))
        timestamps_ms = np.array(feats_i3d.get("timestamps_ms", []), dtype=float)

        if timestamps_ms.size > 0:
            duration = float(timestamps_ms[-1] / 1000.0)
        else:
            duration = 0.0

        rgb_path = CACHE_DIR / f"{req.video_id}_rgb.npy"
        flow_path = CACHE_DIR / f"{req.video_id}_flow.npy"

        if rgb is not None:
            np.save(rgb_path, rgb)
        else:
            rgb_path = None

        if flow is not None:
            np.save(flow_path, flow)
        else:
            flow_path = None

        # ----- 2) VGGish -----
        vggish_path = None
        if VGGISH_EXTRACTOR is not None:
            print(f"[VF] Extracting VGGish features cho video_id={req.video_id} ...")
            feats_vgg = VGGISH_EXTRACTOR.extract(video_path)
            vgg_arr = feats_vgg.get("vggish")
            if vgg_arr is not None:
                vggish_path = CACHE_DIR / f"{req.video_id}_vggish.npy"
                np.save(vggish_path, vgg_arr)
            else:
                print("[VF][WARN] feats_vgg không có key 'vggish', bỏ qua lưu npy.")

        return ExtractResponse(
            video_id=req.video_id,
            # rgb_features_path=str(rgb_path) if rgb_path else None,
            # flow_features_path=str(flow_path) if flow_path else None,
            vggish_features_path=str(vggish_path) if vggish_path else None,
            duration=duration,
        )

    except HTTPException:
        # đã raise ở trên -> giữ nguyên
        raise
    except Exception as e:
        import traceback

        print("[VF][ERROR] Lỗi khi extract:")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi nội bộ khi trích đặc trưng: {e}",
        )


# ========== CHẠY DIRECT ==========
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "video_features.vf_server:vf_app",
        host="0.0.0.0",
        port=8004,
        reload=True,
    )
