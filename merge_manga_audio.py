#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
漫画与音频自动合并工具 v4
使用更高速的 ffmpeg lavfi + overlay 滤镜方案，基于最大常用尺寸构建画布。
支持 H.265 / H.264 编码切换、音频补全、尾部延迟、zip 音频直接输入等精确定制。
"""

import argparse
import asyncio
import datetime
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional

from PIL import Image

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# ============================================================================
# 配置和工具类
# ============================================================================

def setup_logger() -> logging.Logger:
    logger = logging.getLogger("MangaAudioMerger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    ch = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', '%Y-%m-%d %H:%M:%S')
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger

logger = setup_logger()

def natural_sort_key(s: str) -> List[str | int]:
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]

@dataclass
class ImageInfo:
    path: Path
    width: int
    height: int

@dataclass
class AudioInfo:
    path: Path
    duration: float

@dataclass
class SegmentInfo:
    index: int
    image_path: Path
    audio_path: Optional[Path]
    original_duration: float
    duration: float
    is_cover: bool

# ============================================================================
# 异步操作
# ============================================================================

async def run_subprocess(cmd: List[str], desc: str = "Command") -> Tuple[bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_msg = stderr.decode('utf-8', errors='ignore')
        logger.error(f"{desc} 失败: {' '.join(cmd)}\n{err_msg}")
        raise RuntimeError(f"{desc} 失败。返回码: {proc.returncode}")
    return stdout, stderr

async def get_audio_duration(file_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(file_path)
    ]
    stdout, _ = await run_subprocess(cmd, "ffprobe 获取时长")
    data = json.loads(stdout)
    return float(data['format']['duration'])

# ============================================================================
# 核心逻辑
# ============================================================================

class MergingPipeline:
    # 分辨率别名映射表（名称 → 目标高度，与 NNNNp 保持一致的等比缩放逻辑）
    RESOLUTION_ALIASES: dict[str, int] = {
        "720p": 720,
        "1080p": 1080,
        "2k": 1440,    # QHD 2560x1440
        "4k": 2160,    # UHD 3840x2160
    }

    def __init__(self, audio_dir: Path, manga_dir: Path, cover_name: Optional[str], 
                 extra_res: Optional[List[str]] = None, keep_original_res: bool = False,
                 use_h265: bool = False, min_duration: float = 5.0, tail_delay: float = 0.0,
                 output_name: str = "output"):
        self.audio_dir = audio_dir
        self.manga_dir = manga_dir
        self.cover_name = cover_name
        self.extra_res = extra_res or []
        self.keep_original_res = keep_original_res
        self.use_h265 = use_h265
        self.min_duration = min_duration
        self.tail_delay = tail_delay
        self.output_name = output_name
        
        self.fps = 25
        self.sample_rate = 44100
        self.has_nvenc_h264 = False
        self.has_nvenc_hevc = False
        self.total_start_time = time.perf_counter()
        # zip 解压后的临时目录，execute 退出时清理
        self._audio_temp_dir: Optional[tempfile.TemporaryDirectory] = None
        
    async def check_nvenc(self):
        try:
            stdout, _ = await run_subprocess(["ffmpeg", "-hide_banner", "-encoders"], "检查编码器")
            if b"h264_nvenc" in stdout:
                self.has_nvenc_h264 = True
            if b"hevc_nvenc" in stdout:
                self.has_nvenc_hevc = True
                
            if self.has_nvenc_h264 or self.has_nvenc_hevc:
                logger.info("检测到 NVIDIA GPU (NVENC)，将使用硬件加速！")
                return
        except Exception:
            pass
        logger.info("未检测到 GPU 加速，将完全使用 CPU 进行编码。")

    async def gather_images(self) -> List[ImageInfo]:
        images = []
        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
        
        for p in self.manga_dir.iterdir():
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith("."):
                images.append(p)
        
        images.sort(key=lambda p: natural_sort_key(p.stem))
        
        result = []
        for p in images:
            with Image.open(p) as img:
                w, h = img.size
                result.append(ImageInfo(p, w, h))
        return result

    async def gather_audios(self) -> List[AudioInfo]:
        """从文件夹或 zip 压缩包中收集音频文件，统一返回 AudioInfo 列表。"""
        audios: List[Path] = []
        valid_exts = {".mp4", ".mp3", ".wav", ".m4a"}
        audio_source = self.audio_dir
        
        # ---- 判断是否为 zip 文件 ----
        if audio_source.suffix.lower() == ".zip":
            logger.info(f"检测到 zip 压缩包：{audio_source.name}，正在解压至临时目录...")
            self._audio_temp_dir = tempfile.TemporaryDirectory(prefix="manga_audio_zip_")
            extract_root = Path(self._audio_temp_dir.name)
            with zipfile.ZipFile(audio_source, 'r') as zf:
                zf.extractall(extract_root)
            logger.info(f"解压完成，临时目录：{extract_root}")
            audio_source = extract_root  # 后续从解压目录扫描
        
        # ---- 递归扫描（支持子文件夹）----
        for p in sorted(audio_source.rglob("*"), key=lambda x: natural_sort_key(x.stem)):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith("."):
                audios.append(p)
        
        # 按文件名自然排序（不受路径层级影响）
        audios.sort(key=lambda p: natural_sort_key(p.stem))
        logger.info(f"共找到 {len(audios)} 个音频文件")
        
        tasks = [get_audio_duration(p) for p in audios]
        durations = await asyncio.gather(*tasks)
        
        return [AudioInfo(p, d) for p, d in zip(audios, durations)]

    def _parse_extra_res_label(self, label: str) -> Optional[int]:
        """将分辨率标签解析为目标高度（像素），支持别名和 NNNNp 格式。"""
        key = label.strip().lower()
        # 优先查别名表
        if key in self.RESOLUTION_ALIASES:
            return self.RESOLUTION_ALIASES[key]
        # 尝试解析 NNNNp 格式
        m = re.fullmatch(r'(\d+)p?', key)
        if m:
            return int(m.group(1))
        logger.warning(f"无法识别的分辨率标签: '{label}'，已跳过")
        return None

    def calc_resolutions(self, images: List[ImageInfo]) -> Tuple[Tuple[int, int], List[Tuple[int, int]]]:
        sizes_counter = Counter((img.width, img.height) for img in images)
        top_n = sizes_counter.most_common(5)
        logger.info(f"统计出的最高频的图片尺寸为：{top_n}")
        
        best_size = max([s for s, count in top_n], key=lambda x: x[0]*x[1])
        logger.info(f"在常见尺寸中，为了保证不损失画质，选取了最大规格做为主画面分辨率：{best_size[0]}x{best_size[1]}")
        
        out_w = best_size[0] if best_size[0] % 2 == 0 else best_size[0] + 1
        out_h = best_size[1] if best_size[1] % 2 == 0 else best_size[1] + 1
        
        # 降级逻辑：如果不强制保留原图且使用硬解，若超出限制则等比压缩
        max_dim = max(out_w, out_h)
        # H264极限约为4096， HEVC极限约为8192
        limit = 8192 if self.use_h265 else 4096
        has_hardware = self.has_nvenc_hevc if self.use_h265 else self.has_nvenc_h264
        
        if has_hardware and not self.keep_original_res and max_dim > limit:
            scale = limit / max_dim
            new_w = int(out_w * scale)
            new_h = int(out_h * scale)
            out_w = new_w if new_w % 2 == 0 else new_w + 1
            out_h = new_h if new_h % 2 == 0 else new_h + 1
            logger.warning(f"为兼容显卡最大极限 ({limit})，分辨率已自动安全等比缩放至：{out_w}x{out_h} (需保留最高画质可加 --keep_original_res)")
        
        # 解析所有额外分辨率
        extra_list: List[Tuple[int, int]] = []
        for label in self.extra_res:
            target_height = self._parse_extra_res_label(label)
            if target_height is None:
                continue
            scale_ratio = target_height / out_h
            scaled_w = int(out_w * scale_ratio)
            extra_w = scaled_w if scaled_w % 2 == 0 else scaled_w + 1
            extra_h = target_height if target_height % 2 == 0 else target_height + 1
            extra_list.append((extra_w, extra_h))
            logger.info(f"计算得出的额外分辨率为: {extra_w}x{extra_h} (基于 '{label}' 等比缩放至 {target_height}p)")
                
        return (out_w, out_h), extra_list

    async def build_segments(self, images: List[ImageInfo], audios: List[AudioInfo]) -> List[SegmentInfo]:
        segments = []
        cover_image = None
        
        logger.info("\n========= 详细对应映射 Logs =========")
        if self.cover_name:
            for img in images:
                if img.path.name == self.cover_name:
                    cover_image = img
                    break
            if cover_image:
                images = [img for img in images if img.path.name != self.cover_name]
                act_dur = max(self.min_duration, 5.0) + self.tail_delay
                segments.append(SegmentInfo(
                    index=0,
                    image_path=cover_image.path,
                    audio_path=None,
                    original_duration=5.0,
                    duration=act_dur,
                    is_cover=True
                ))
                logger.info(f"封面片段 | 图片: {cover_image.path.name:<12} ({cover_image.width}x{cover_image.height}) "
                            f"| 无关联音频 (原设基准5秒) -> 加延迟后总段长: {act_dur:.2f}s")
            else:
                logger.warning(f"未找到指定的封面文件: {self.cover_name}")

        match_len = min(len(images), len(audios))
        for i in range(match_len):
            img = images[i]
            aud = audios[i]
            
            # 时长打底与等待
            base_dur = max(self.min_duration, aud.duration)
            act_dur = base_dur + self.tail_delay
            
            segments.append(SegmentInfo(
                index=len(segments),
                image_path=img.path,
                audio_path=aud.path,
                original_duration=aud.duration,
                duration=act_dur,
                is_cover=False
            ))
            logger.info(f"普通片段 | 图片: {img.path.name:<12} ({img.width}x{img.height}) "
                        f"| 音频: {aud.path.name:<12} | 原音频时长: {aud.duration:>5.2f}s "
                        f"| {self.min_duration}s补底+延迟 -> 总段长: {act_dur:>5.2f}s")
                        
        logger.info("=====================================\n")
        return segments

    def get_vcodec(self, max_dim: int, is_fast_preset: bool = False) -> List[str]:
        """动态获取当前最适合的编码器参数组（含显式质量控制参数）。

        NVENC 使用 -rc vbr + -cq（恒定质量 VBR），软件编码使用 -crf。
        显式指定质量参数可防止二次编码时因缺少码率约束导致文件膨胀。
        """
        if self.use_h265:
            if self.has_nvenc_hevc and max_dim <= 8192:
                return ["-c:v", "hevc_nvenc", "-preset", "p4",
                        "-rc", "vbr", "-cq", "28"]
            return ["-c:v", "libx265", "-preset", "fast" if is_fast_preset else "medium",
                    "-crf", "28"]
        else:
            if self.has_nvenc_h264 and max_dim <= 4096:
                return ["-c:v", "h264_nvenc", "-preset", "p4",
                        "-rc", "vbr", "-cq", "23"]
            return ["-c:v", "libx264", "-preset", "fast" if is_fast_preset else "veryfast",
                    "-crf", "23"]

    async def encode_segment(self, sem: asyncio.Semaphore, seg: SegmentInfo, out_res: Tuple[int, int], temp_dir: Path) -> Tuple[Path, float]:
        start_t = time.perf_counter()
        out_w, out_h = out_res
        out_path = temp_dir / f"chunk_{seg.index:04d}.mp4"
        
        vcodec = self.get_vcodec(max(out_w, out_h), is_fast_preset=False)
        vf = f"[1:v]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[scaled];[0:v][scaled]overlay=(W-w)/2:(H-h)/2,format=yuv420p"
        
        cmd = [
            "ffmpeg", "-y", "-v", "warning",
            "-f", "lavfi",
            # 注意不再限定 color 的 duration，交给 -t 限定总时间以配合静音音频补底策略
            "-i", f"color=black:s={out_w}x{out_h}:r={self.fps}",
            "-i", str(seg.image_path)
        ]

        if seg.is_cover or not seg.audio_path:
            cmd.extend([
                "-f", "lavfi",
                "-i", f"anullsrc=r={self.sample_rate}:cl=stereo"
            ])
        else:
            cmd.extend(["-i", str(seg.audio_path)])

        cmd.extend([
            "-filter_complex", vf,
            *vcodec,
            "-c:a", "aac", "-ar", str(self.sample_rate), "-ac", "2", "-b:a", "192k",
            # 使用 apad 让音频无限延伸，用 -t 精确切断视频总长
            "-af", "apad",
            "-t", str(seg.duration),
            str(out_path)
        ])

        async with sem:
            await run_subprocess(cmd, f"片段编码 {seg.index}")
            
        return out_path, time.perf_counter() - start_t

    async def execute(self):
        logger.info("============================================================")
        logger.info("开始处理生成漫画视频 (高速优化版 / H.264/5 智能处理)")
        logger.info("============================================================")
        
        await self.check_nvenc()

        images, audios = await asyncio.gather(self.gather_images(), self.gather_audios())
        if not images or not audios:
            raise ValueError("未找到图片或音频，请检查目标文件夹。")

        base_res, extra_res_list = self.calc_resolutions(images)
        segments = await self.build_segments(images, audios)

        timestr = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path.cwd()
        # 用音频来源命名（文件夹名 or zip stem，去掉非法文件名字符）
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', self.output_name)
        
        try:
            with tempfile.TemporaryDirectory(prefix="manga_audio_temp_") as temp_dir:
                temp_path = Path(temp_dir)
                logger.info(f"\n>> 开始并行片段渲染 (共 {len(segments)} 段)...")
                
                concurrency = 4 if (self.has_nvenc_hevc or self.has_nvenc_h264) else min(8, os.cpu_count() or 4)
                sem = asyncio.Semaphore(concurrency)
                
                encode_start = time.perf_counter()
                tasks = [self.encode_segment(sem, seg, base_res, temp_path) for seg in segments]
                
                chunk_paths = []
                for f in asyncio.as_completed(tasks):
                    chunk_path, cost_t = await f
                    chunk_paths.append(chunk_path)
                    logger.info(f"  -> 已完成片段: {chunk_path.name} | 耗时 {cost_t:.2f}s 进度: ({len(chunk_paths)}/{len(segments)})")
                    
                chunk_paths.sort(key=lambda p: p.name)
                logger.info(f"渲染全部片段总耗时: {time.perf_counter() - encode_start:.2f} 秒")

                logger.info("\n>> 正在无损合并视频...")
                concat_start = time.perf_counter()
                concat_list = temp_path / "concat.txt"
                with open(concat_list, "w", encoding="utf-8") as f:
                    for chunk in chunk_paths:
                        safe_path = str(chunk).replace('\\', '/')
                        f.write(f"file '{safe_path}'\n")

                out_original = output_dir / f"{safe_name}_{base_res[0]}x{base_res[1]}_{timestr}.mp4"
                concat_cmd = [
                    "ffmpeg", "-y", "-v", "warning",
                    "-f", "concat", "-safe", "0",
                    "-i", str(concat_list),
                    "-c", "copy",
                    str(out_original)
                ]
                await run_subprocess(concat_cmd, "合并视频")
                logger.info(f"生成主分辨率成功 (耗时 {time.perf_counter()-concat_start:.2f} 秒): {out_original.name}")

                for idx, extra_res in enumerate(extra_res_list, 1):
                    logger.info(f"\n>> 正在生成额外分辨率 [{idx}/{len(extra_res_list)}]: {extra_res[0]}x{extra_res[1]}...")
                    extra_start = time.perf_counter()
                    out_extra = output_dir / f"{safe_name}_{extra_res[0]}x{extra_res[1]}_{timestr}.mp4"
                    
                    vcodec = self.get_vcodec(max(extra_res[0], extra_res[1]), is_fast_preset=True)
                    scale_cmd = [
                        "ffmpeg", "-y", "-v", "warning",
                        "-i", str(out_original),
                        "-vf", f"scale={extra_res[0]}:{extra_res[1]}",
                        *vcodec,
                        "-c:a", "copy",
                        str(out_extra)
                    ]
                    await run_subprocess(scale_cmd, f"缩放额外分辨率视频 {extra_res[0]}x{extra_res[1]}")
                    logger.info(f"生成额外分辨率成功 (耗时 {time.perf_counter()-extra_start:.2f} 秒): {out_extra.name}")

        finally:
            # 清理 zip 解压的临时目录
            if self._audio_temp_dir is not None:
                self._audio_temp_dir.cleanup()
                logger.info("已清理 zip 解压临时目录")

        logger.info(f"\n全部任务处理完毕！程序完整耗时: {time.perf_counter() - self.total_start_time:.2f} 秒")


async def main():
    parser = argparse.ArgumentParser(description="漫画多音频合并成视频")
    parser.add_argument("--audio_dir", required=True,
                        help="音频所在的文件夹 或 zip 压缩包路径 (如 ./audio_mp4 或 RJ01234.zip)")
    parser.add_argument("--manga_dir", required=True, help="漫画图片所在的文件夹 (如 ./manga4)")
    parser.add_argument("--cover", help="指定的封面图片文件名 (如 000.jpg)")
    parser.add_argument("--extra_res", nargs="*", default=[],
                        help="额外的视频分辨率，可指定多个 (如 --extra_res 1080p 2k)。"
                             "支持的别名: 720p, 1080p, 2k(1440p), 4k(2160p)，也可直接写数字如 1440p")
    parser.add_argument("--keep_original_res", action="store_true",
                        help="强制保留超大原图分辨率 (因此可能回退至 CPU 编码)")
    parser.add_argument("--use_h265", action="store_true",
                        help="使用 H.265 (HEVC) 高级编码器进行原画压制（否则默认全兼容标准 H.264）")
    parser.add_argument("--min_duration", type=float, default=5.0,
                        help="如果音频不足此秒数，系统自动将画面和无声补足到此时长 (默认为5秒)")
    parser.add_argument("--tail_delay", type=float, default=0.0,
                        help="每个片段末尾额外停留时间（秒），默认 0")
    
    args = parser.parse_args()
    audio_path = Path(args.audio_dir)
    
    # 自动从 audio_dir 推导输出文件名前缀
    #   zip 文件 → stem（去掉 .zip），文件夹 → 文件夹名
    output_name = audio_path.stem if audio_path.suffix.lower() == ".zip" else audio_path.name
    
    pipeline = MergingPipeline(
        audio_dir=audio_path, 
        manga_dir=Path(args.manga_dir), 
        cover_name=args.cover, 
        extra_res=args.extra_res or [], 
        keep_original_res=args.keep_original_res,
        use_h265=args.use_h265,
        min_duration=args.min_duration,
        tail_delay=args.tail_delay,
        output_name=output_name,
    )
    
    try:
        await pipeline.execute()
    except Exception as e:
        logger.error(f"应用执行中发生错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
