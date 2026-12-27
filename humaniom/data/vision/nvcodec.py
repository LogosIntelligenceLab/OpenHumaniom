"""Optional NVDEC decoding for validated, already rendered training videos."""
from fractions import Fraction

_READER = None


class _NVCodecReader:
    def __init__(self):
        import PyNvVideoCodec as nvc
        import torch

        self.nvc, self.torch = nvc, torch
        self.reader = None
        self.path = None
        self.bounds = (0, 0)
        torch.cuda.set_device(0)  # The isolated helper exposes this rank's GPU only.

    def read(self, request):
        torch = self.torch
        path = str(request['video_path'])
        height, width = map(int, request['canvas_hw'])
        bounds = (max(self.bounds[0], height), max(self.bounds[1], width))
        if self.reader is None or bounds != self.bounds:
            self.reader = self.nvc.SimpleDecoder(
                path, gpu_id=0, use_device_memory=True,
                max_width=bounds[1], max_height=bounds[0],
                decoder_cache_size=4, need_scanned_stream_metadata=True,
                output_color_type=self.nvc.OutputColorType.RGBP,
            )
            self.bounds = bounds
        elif path != self.path:
            torch.cuda.current_stream().synchronize()
            self.reader.reconfigure_decoder(path)
        self.path = path
        ids = [int(i) for i in request['frame_indices']]
        if not ids or min(ids) < 0 or max(ids) >= int(request['frames']):
            raise ValueError('Rendered video ordinal is outside its complete timeline')
        unique = sorted(set(ids))
        decoded = self.reader.get_batch_frames_by_index(unique)
        if len(decoded) != len(unique):
            raise ValueError('NVDEC did not return every requested rendered frame')
        scale = Fraction(str(request['fps'])) * Fraction(str(request['time_base']))
        expected = [round(Fraction(i) / scale) for i in unique]
        if [int(frame.getPTS()) for frame in decoded] != expected:
            raise ValueError('NVDEC rendered frame PTS differs from the requested ordinal')
        frames = torch.stack([torch.from_dlpack(frame) for frame in decoded])
        if (frames.device.type != 'cuda' or frames.dtype != torch.uint8
                or tuple(frames.shape) != (len(unique), 3, height, width)):
            raise ValueError('NVDEC rendered frames have an unexpected layout')
        inverse = {i: n for n, i in enumerate(unique)}
        frames = frames[[inverse[i] for i in ids]]
        return (frames.float() / 255.0).cpu().contiguous().numpy()


def read_normalized_nvcodec_frames(request):
    global _READER
    if _READER is None:
        _READER = _NVCodecReader()
    return _READER.read(request)
