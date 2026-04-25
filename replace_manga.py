#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频漫画图片替换工具 v3.5

功能：
1. lavfi优化编码（快9倍）
2. GPU加速（NVENC）/ CPU可选
3. 批量提取帧 + 多线程哈希
4. 顺序检测切换点
5. 命令行参数支持
6. Ctrl+C 中断支持
7. 详细耗时统计
8. 纯色帧支持（黑/白/任意纯色）
9. 横图黑边检测与匹配
10. 统一输出尺寸（使用最常见的漫画尺寸）
11. 强制顺序匹配模式（跳过特征匹配，按漫画目录顺序分配）
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import imagehash
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    pass


# 全局中断标志
_interrupted = False


def signal_handler(signum, frame):
    """处理Ctrl+C信号"""
    global _interrupted
    _interrupted = True
    print("\n\n[!] 收到中断信号，正在安全退出...")


def check_interrupted():
    """检查是否被中断"""
    if _interrupted:
        raise KeyboardInterrupt("用户中断")


def format_time(seconds: float) -> str:
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m{s:.1f}s"
    else:
        h, remainder = divmod(seconds, 3600)
        m, s = divmod(remainder, 60)
        return f"{int(h)}h{int(m)}m{s:.0f}s"


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """RGB转十六进制颜色"""
    return f"#{r:02x}{g:02x}{b:02x}"


def detect_black_bars(img: Image.Image, black_threshold: int = 20, white_threshold: int = 235) -> tuple[int, int, int, int]:
    """
    检测图片上下左右的黑边或白边（兼容边框）
    
    Args:
        img: PIL图片
        black_threshold: 黑色亮度阈值（低于此值视为黑边）
        white_threshold: 白色亮度阈值（高于此值视为白边）
    
    Returns:
        (top, bottom, left, right) 边缘像素数
    """
    arr = np.array(img.convert("L"))
    h, w = arr.shape
    
    def is_bar(line):
        mean_val = np.mean(line)
        return mean_val <= black_threshold or mean_val >= white_threshold
        
    # 检测顶部边界
    top = 0
    for i in range(h):
        if not is_bar(arr[i, :]):
            break
        top = i + 1
    
    # 检测底部边界
    bottom = 0
    for i in range(h - 1, -1, -1):
        if not is_bar(arr[i, :]):
            break
        bottom = h - i
    
    # 排除已被识别的上下边界，防止上下白边干扰左右边界的均值计算
    valid_h_start = min(top, h - 1)
    valid_h_end = max(h - bottom, valid_h_start + 1)
    
    # 检测左侧边界
    left = 0
    for i in range(w):
        if not is_bar(arr[valid_h_start:valid_h_end, i]):
            break
        left = i + 1
    
    # 检测右侧边界
    right = 0
    for i in range(w - 1, -1, -1):
        if not is_bar(arr[valid_h_start:valid_h_end, i]):
            break
        right = w - i
    
    return top, bottom, left, right


def crop_black_bars(img: Image.Image, bars: tuple[int, int, int, int]) -> Image.Image:
    """裁剪黑边"""
    top, bottom, left, right = bars
    w, h = img.size
    
    new_left = left
    new_right = w - right
    new_top = top
    new_bottom = h - bottom
    
    if new_right <= new_left or new_bottom <= new_top:
        return img
    
    return img.crop((new_left, new_top, new_right, new_bottom))


def setup_logging(log_dir: Path) -> logging.Logger:
    """配置日志系统"""
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"replace_manga_{timestamp}.log"
    
    logger = logging.getLogger("MangaReplacer")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
    
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    
    class SafeFormatter(logging.Formatter):
        def format(self, record):
            msg = super().format(record)
            msg = msg.replace('\u2713', '[OK]')
            msg = msg.replace('\u2717', '[X]')
            return msg
    
    ch.setFormatter(SafeFormatter("%(message)s"))
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    logger.info(f"日志文件: {log_file}")
    return logger


@dataclass
class FrameInfo:
    """帧信息"""
    index: int
    time_sec: float
    path: Path
    phash: imagehash.ImageHash | None = None
    phash_cropped: imagehash.ImageHash | None = None  # 去除黑边后的哈希
    is_solid_color: bool = False
    solid_color: tuple[int, int, int] | None = None
    brightness: float = 0.0
    color_std: float = 0.0
    black_bars: tuple[int, int, int, int] = (0, 0, 0, 0)  # 黑边(上下左右)
    has_vertical_bars: bool = False  # 是否有明显的上下黑边


@dataclass
class TimeSegment:
    """时间段映射"""
    start_time: float
    end_time: float
    manga_index: int = -1
    manga_path: Path | None = None
    matched_distance: int = 0
    is_solid_color: bool = False
    solid_color: tuple[int, int, int] | None = None
    is_horizontal: bool = False  # 是否为横图（需要上下黑边居中）
    
    @property
    def duration(self) -> float:
        return self.end_time - self.start_time
    
    @property
    def color_hex(self) -> str:
        if self.solid_color:
            return rgb_to_hex(*self.solid_color)
        return "#000000"


@dataclass
class VideoInfo:
    """视频信息"""
    width: int
    height: int
    fps: float
    duration: float
    total_frames: int


class MangaVideoReplacer:
    """漫画视频替换器"""
    
    def __init__(
        self,
        video_path: str | Path,
        manga_dir: str | Path,
        output_dir: str | Path | None = None,
        sample_fps: float = 2.0,
        hash_size: int = 16,
        min_similarity: float = 85.0,
        solid_color_std_threshold: float = 10.0,
        change_threshold: int = 10,
        max_workers: int = 8,
        use_gpu: bool = False,
        output_mode: str = "both",
        force_order: bool = False,
    ) -> None:
        self.video_path = Path(video_path)
        self.manga_dir = Path(manga_dir)
        self.output_dir = Path(output_dir) if output_dir else self.video_path.parent
        self.sample_fps = sample_fps
        self.hash_size = hash_size
        self.min_similarity = min_similarity
        self.match_threshold = int((1.0 - min_similarity / 100.0) * (hash_size ** 2))
        self.solid_color_std_threshold = solid_color_std_threshold
        self.change_threshold = change_threshold
        self.max_workers = max_workers
        self.use_gpu = use_gpu
        self.output_mode = output_mode
        self.force_order = force_order
        
        self.output_dir.mkdir(exist_ok=True)
        self.logger = setup_logging(self.output_dir)
        
        self._video_info: VideoInfo | None = None
        self._manga_images: list[Path] = []
        self._manga_hashes: dict[int, imagehash.ImageHash] = {}
        self._manga_sizes: dict[int, tuple[int, int]] = {}  # 漫画尺寸
        self._common_size: tuple[int, int] | None = None  # 最常见尺寸
        self._temp_dir: Path | None = None
        self._timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self._gpu_available = self._check_gpu() if use_gpu else False
    
    def _check_gpu(self) -> bool:
        try:
            cmd = ["ffmpeg", "-hide_banner", "-encoders"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if "h264_nvenc" in result.stdout:
                self.logger.info("  检测到 NVIDIA GPU 编码器 (h264_nvenc)")
                return True
        except Exception:
            pass
        self.logger.info("  未检测到 GPU 编码器，使用 CPU")
        return False
    
    def _get_encoder_args(self) -> list[str]:
        if self._gpu_available:
            return ["-c:v", "h264_nvenc", "-preset", "p1"]
        else:
            return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"]
    
    def _get_output_filename(self, size_type: str) -> Path:
        stem = self.video_path.stem
        return self.output_dir / f"{stem}_{size_type}_{self._timestamp}.mp4"
    
    def _cleanup(self):
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self.logger.debug(f"已清理临时目录: {self._temp_dir}")
    
    def run(self) -> list[Path]:
        try:
            return self._run_internal()
        except KeyboardInterrupt:
            self.logger.warning("\n操作已被用户中断")
            self._cleanup()
            raise
        except Exception as e:
            self.logger.error(f"发生错误: {e}")
            self._cleanup()
            raise
    
    def _run_internal(self) -> list[Path]:
        total_start = time.perf_counter()
        
        self.logger.info("=" * 70)
        self.logger.info("漫画视频替换工具 v3.5 (支持横图黑边+强制顺序)")
        self.logger.info("=" * 70)
        self.logger.info(f"  编码器: {'GPU (NVENC)' if self._gpu_available else 'CPU (libx264)'}")
        self.logger.info(f"  输出模式: {self.output_mode}")
        if self.force_order:
            self.logger.info("  匹配模式: 强制顺序匹配")
        
        self.logger.info("\n[1/6] 获取视频信息...")
        check_interrupted()
        video_info = self.get_video_info()
        self._log_video_info(video_info)
        
        self.logger.info("\n[2/6] 加载漫画图片...")
        check_interrupted()
        self._load_and_hash_manga()
        
        self.logger.info("\n[3/6] 批量提取视频帧...")
        check_interrupted()
        frames = self._extract_frames_batch(video_info)
        
        self.logger.info("\n[4/6] 计算帧特征哈希...")
        check_interrupted()
        self._compute_frame_hashes(frames)
        
        if self.force_order:
            self.logger.info("\n[5/6] 检测漫画切换点 (强制顺序模式)...")
        else:
            self.logger.info("\n[5/6] 检测漫画切换点...")
        check_interrupted()
        segments = self._detect_segments(frames, video_info, force_order=self.force_order)
        
        if not self.force_order:
            has_unmatched = any(not seg.is_solid_color and seg.manga_index == -1 for seg in segments)
            if has_unmatched:
                self.logger.warning("\n[!] ==========================================================")
                self.logger.warning("[!] 检测到有未匹配的有效片段！请检查日志中的“未匹配”提示。")
                self.logger.warning("[!] 可能的原因: 1. 图片与视频有较多不一致  2. 过多复杂动画  3. 阈值设置过于严格")
                self.logger.warning("[!] ==========================================================\n")
                if sys.stdin.isatty():
                    ans = input(">>> 是否继续？(y=继续生成/未匹配显示黑屏, f=强制顺序匹配, n=取消) [n]: ").strip().lower()
                    if ans == 'f':
                        self.logger.info("\n[5/6] 使用强制顺序匹配重新检测...")
                        segments = self._detect_segments(frames, video_info, force_order=True)
                    elif ans != 'y':
                        self.logger.info("操作已取消。日志文件已保留，排查完毕后可重新运行。")
                        self._cleanup()
                        return []
                else:
                    self.logger.warning("非交互式终端，默认继续生成视频...")

        self.logger.info("\n[6/6] 生成输出视频...")
        outputs: list[Path] = []
        
        if self.output_mode in ("both", "original"):
            check_interrupted()
            out = self._compose_video(segments, video_info, use_original_size=True)
            outputs.append(out)
        
        if self.output_mode in ("both", "video"):
            check_interrupted()
            out = self._compose_video(segments, video_info, use_original_size=False)
            outputs.append(out)
        
        self._cleanup()
        
        total_elapsed = time.perf_counter() - total_start
        
        self.logger.info("\n" + "=" * 70)
        self.logger.info("完成!")
        self.logger.info(f"  总耗时: {format_time(total_elapsed)}")
        for out in outputs:
            self.logger.info(f"  -> {out}")
        self.logger.info("=" * 70)
        
        return outputs
    
    def _log_video_info(self, info: VideoInfo) -> None:
        self.logger.info(f"  视频: {self.video_path.name}")
        self.logger.info(f"  分辨率: {info.width}x{info.height}")
        self.logger.info(f"  帧率: {info.fps:.3f} fps")
        self.logger.info(f"  时长: {info.duration:.2f}s ({info.duration/60:.1f}分钟)")
    
    def get_video_info(self) -> VideoInfo:
        if self._video_info:
            return self._video_info
        
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", str(self.video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        
        video_stream = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
        if not video_stream:
            raise ValueError("未找到视频流")
        
        fps_parts = video_stream["r_frame_rate"].split("/")
        fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else float(fps_parts[0])
        duration = float(data["format"]["duration"])
        
        self._video_info = VideoInfo(
            width=video_stream["width"],
            height=video_stream["height"],
            fps=fps,
            duration=duration,
            total_frames=int(fps * duration)
        )
        return self._video_info
    
    def _load_and_hash_manga(self) -> None:
        """加载漫画图片并计算哈希，统计尺寸"""
        patterns = ["*.jpg", "*.jpeg", "*.png", "*.webp"]
        images: list[Path] = []
        for pattern in patterns:
            images.extend(self.manga_dir.glob(pattern))
        
        images = [p for p in images if not p.stem.startswith(".")]
        
        def extract_num(p: Path) -> int:
            m = re.search(r"(\d+)", p.stem)
            return int(m.group(1)) if m else 0
        
        images.sort(key=extract_num)
        self._manga_images = images
        
        self.logger.info(f"  共 {len(images)} 张漫画图片")
        
        size_counter: Counter = Counter()
        
        for i, img_path in enumerate(images):
            check_interrupted()
            img = Image.open(img_path)
            size = img.size
            self._manga_sizes[i] = size
            size_counter[size] += 1
            
            phash = imagehash.phash(img, hash_size=self.hash_size)
            self._manga_hashes[i] = phash
            self.logger.debug(f"  [{i+1:02d}] {img_path.name} ({size[0]}x{size[1]})")
        
        # 找出最常见的尺寸
        if size_counter:
            self._common_size = size_counter.most_common(1)[0][0]
            self.logger.info(f"  最常见尺寸: {self._common_size[0]}x{self._common_size[1]}")
    
    def _extract_frames_batch(self, video_info: VideoInfo) -> list[FrameInfo]:
        self._temp_dir = Path(tempfile.mkdtemp(prefix="manga_frames_"))
        self.logger.info(f"  临时目录: {self._temp_dir}")
        
        total_frames = int(video_info.duration * self.sample_fps)
        self.logger.info(f"  预计提取 {total_frames} 帧")
        
        output_pattern = self._temp_dir / "frame_%06d.jpg"
        
        cmd = [
            "ffmpeg", "-y", "-v", "warning",
            "-i", str(self.video_path),
            "-vf", f"fps={self.sample_fps}",
            "-q:v", "2",
            str(output_pattern)
        ]
        
        self.logger.info("  正在提取帧...")
        subprocess.run(cmd, check=True)
        
        frame_files = sorted(self._temp_dir.glob("frame_*.jpg"))
        frames = [
            FrameInfo(index=i, time_sec=i / self.sample_fps, path=p)
            for i, p in enumerate(frame_files)
        ]
        
        self.logger.info(f"  已提取 {len(frames)} 帧")
        return frames
    
    def _compute_frame_hashes(self, frames: list[FrameInfo]) -> None:
        """多线程计算帧哈希，检测纯色帧和黑边"""
        def process_frame(frame: FrameInfo) -> FrameInfo:
            try:
                img = Image.open(frame.path)
                img_array = np.array(img)
                
                # 计算颜色标准差
                if len(img_array.shape) == 3:
                    std_per_channel = np.std(img_array, axis=(0, 1))
                    frame.color_std = float(np.mean(std_per_channel))
                    mean_color = np.mean(img_array, axis=(0, 1)).astype(int)
                    avg_color = tuple(mean_color[:3])
                else:
                    frame.color_std = float(np.std(img_array))
                    gray_val = int(np.mean(img_array))
                    avg_color = (gray_val, gray_val, gray_val)
                
                gray = img.convert("L")
                frame.brightness = float(np.array(gray).mean())
                
                # 判断纯色
                if frame.color_std < self.solid_color_std_threshold:
                    frame.is_solid_color = True
                    frame.solid_color = avg_color
                    frame.phash = imagehash.phash(img, hash_size=self.hash_size)
                else:
                    frame.is_solid_color = False
                    
                    # 检测黑边
                    frame.black_bars = detect_black_bars(img)
                    top, bottom, left, right = frame.black_bars
                    
                    # 上下黑边都超过10像素视为有明显黑边
                    frame.has_vertical_bars = top > 10 and bottom > 10
                    
                    # 计算原图哈希
                    frame.phash = imagehash.phash(img, hash_size=self.hash_size)
                    
                    # 如果有黑边，也计算裁剪后的哈希
                    if frame.has_vertical_bars:
                        cropped = crop_black_bars(img, frame.black_bars)
                        frame.phash_cropped = imagehash.phash(cropped, hash_size=self.hash_size)
                    
            except Exception as e:
                self.logger.error(f"处理帧 {frame.index} 失败: {e}")
            return frame
        
        self.logger.info(f"  使用 {self.max_workers} 线程...")
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(process_frame, f): f for f in frames}
            done = 0
            total = len(frames)
            
            for future in as_completed(futures):
                check_interrupted()
                done += 1
                if done % 200 == 0 or done == total:
                    self.logger.info(f"  进度: {done}/{total} ({done/total*100:.1f}%)")
        
        solid_count = sum(1 for f in frames if f.is_solid_color)
        bars_count = sum(1 for f in frames if f.has_vertical_bars)
        self.logger.info(f"  纯色帧: {solid_count}")
        self.logger.info(f"  带黑边帧: {bars_count}")
    
    def _find_best_match(
        self, 
        frame: FrameInfo, 
        current_manga_idx: int
    ) -> tuple[int, int, bool]:
        """
        找到最佳匹配的漫画
        
        两步匹配：
        1. 先用原图哈希匹配
        2. 如果失败且有黑边，用裁剪后的哈希匹配
        
        Returns:
            (最佳索引, 距离, 是否为横图)
        """
        # 扩大搜索范围：向前提防回退，向后搜索更多防止因单个未匹配而卡死后续匹配
        search_range = range(
            max(0, current_manga_idx - 5),
            min(len(self._manga_images), current_manga_idx + 30)
        )
        
        # 方式1: 原图匹配
        best_idx = current_manga_idx
        best_dist = float("inf")
        
        for idx in search_range:
            dist = frame.phash - self._manga_hashes[idx]
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        
        if best_dist <= self.match_threshold:
            # 检查是否为横图
            manga_size = self._manga_sizes.get(best_idx, (0, 0))
            is_horizontal = manga_size[0] > manga_size[1]  # 宽 > 高
            return best_idx, int(best_dist), is_horizontal
        
        # 方式2: 裁剪后匹配（如果有黑边）
        if frame.has_vertical_bars and frame.phash_cropped:
            best_idx_cropped = current_manga_idx
            best_dist_cropped = float("inf")
            
            for idx in search_range:
                dist = frame.phash_cropped - self._manga_hashes[idx]
                if dist < best_dist_cropped:
                    best_dist_cropped = dist
                    best_idx_cropped = idx
            
            if best_dist_cropped <= self.match_threshold:
                manga_size = self._manga_sizes.get(best_idx_cropped, (0, 0))
                is_horizontal = manga_size[0] > manga_size[1]
                self.logger.debug(f"    裁剪后匹配成功 (d={best_dist_cropped})")
                return best_idx_cropped, int(best_dist_cropped), is_horizontal
        
        # 都失败，返回最接近的
        return best_idx, int(best_dist), False
    
    def _detect_segments(self, frames: list[FrameInfo], video_info: VideoInfo, *, force_order: bool = False) -> list[TimeSegment]:
        """检测漫画切换点，支持纯色帧、横图和强制顺序匹配"""
        segments: list[TimeSegment] = []
        
        valid_frames = [f for f in frames if f.phash is not None]
        
        if not valid_frames:
            self.logger.error("没有有效帧!")
            return segments
        
        self.logger.info(f"  有效帧: {len(valid_frames)}")
        if force_order:
            self.logger.info(f"  模式: 强制顺序匹配 (共 {len(self._manga_images)} 张漫画)")
        
        # 检测切换点
        switch_points: list[int] = [0]
        
        for i in range(1, len(valid_frames)):
            prev = valid_frames[i - 1]
            curr = valid_frames[i]
            
            distance = prev.phash - curr.phash
            
            color_changed = prev.is_solid_color != curr.is_solid_color
            if prev.is_solid_color and curr.is_solid_color:
                if prev.solid_color and curr.solid_color:
                    color_diff = sum(abs(a - b) for a, b in zip(prev.solid_color, curr.solid_color))
                    color_changed = color_diff > 30
            
            if distance > self.change_threshold or color_changed:
                switch_points.append(i)
                self.logger.debug(f"  切换: {curr.time_sec:.2f}s (d={distance})")
        
        self.logger.info(f"  切换点: {len(switch_points)}")
        
        current_manga_idx = 0
        
        for seg_idx, start_idx in enumerate(switch_points):
            check_interrupted()
            end_idx = switch_points[seg_idx + 1] if seg_idx + 1 < len(switch_points) else len(valid_frames)
            
            mid_idx = (start_idx + end_idx) // 2
            rep_frame = valid_frames[mid_idx]
            
            start_time = valid_frames[start_idx].time_sec
            end_time = valid_frames[end_idx - 1].time_sec + (1.0 / self.sample_fps)
            
            # 纯色帧
            if rep_frame.is_solid_color:
                seg = TimeSegment(
                    start_time=start_time,
                    end_time=end_time,
                    is_solid_color=True,
                    solid_color=rep_frame.solid_color
                )
                segments.append(seg)
                
                color_name = f"RGB{rep_frame.solid_color}"
                self.logger.info(
                    f"  [{seg_idx+1}] {start_time:.2f}s-{end_time:.2f}s -> "
                    f"纯色 {color_name} ({seg.color_hex})"
                )
                continue
            
            if force_order:
                # 强制顺序匹配：按顺序分配漫画图片
                if current_manga_idx < len(self._manga_images):
                    manga_size = self._manga_sizes.get(current_manga_idx, (0, 0))
                    is_horizontal = manga_size[0] > manga_size[1]
                    seg = TimeSegment(
                        start_time=start_time,
                        end_time=end_time,
                        manga_index=current_manga_idx,
                        manga_path=self._manga_images[current_manga_idx],
                        matched_distance=-1,
                        is_horizontal=is_horizontal
                    )
                    segments.append(seg)
                    
                    h_marker = " [横图]" if is_horizontal else ""
                    self.logger.info(
                        f"  [{seg_idx+1}] {start_time:.2f}s-{end_time:.2f}s -> "
                        f"{seg.manga_path.name} [顺序#{current_manga_idx+1}]{h_marker}"
                    )
                    current_manga_idx += 1
                else:
                    seg = TimeSegment(
                        start_time=start_time,
                        end_time=end_time,
                        manga_index=-1
                    )
                    segments.append(seg)
                    self.logger.warning(
                        f"  [{seg_idx+1}] {start_time:.2f}s-{end_time:.2f}s -> "
                        f"!!! 漫画图片已用完 (共{len(self._manga_images)}张) !!!"
                    )
            else:
                # 特征匹配漫画
                best_idx, best_dist, is_horizontal = self._find_best_match(rep_frame, current_manga_idx)
                
                if best_dist <= self.match_threshold:
                    seg = TimeSegment(
                        start_time=start_time,
                        end_time=end_time,
                        manga_index=best_idx,
                        manga_path=self._manga_images[best_idx],
                        matched_distance=best_dist,
                        is_horizontal=is_horizontal
                    )
                    segments.append(seg)
                    
                    best_sim = (1.0 - best_dist / (self.hash_size ** 2)) * 100
                    h_marker = " [横图]" if is_horizontal else ""
                    self.logger.info(
                        f"  [{seg_idx+1}] {start_time:.2f}s-{end_time:.2f}s -> "
                        f"{seg.manga_path.name} (相似度: {best_sim:.1f}% >= {self.min_similarity}%){h_marker} (d={best_dist})"
                    )
                    # 匹配成功后更新游标
                    current_manga_idx = best_idx + 1
                else:
                    seg = TimeSegment(
                        start_time=start_time,
                        end_time=end_time,
                        manga_index=-1
                    )
                    segments.append(seg)
                    
                    closest_sim = (1.0 - best_dist / (self.hash_size ** 2)) * 100
                    closest_img = self._manga_images[best_idx].name
                    self.logger.warning(
                        f"  [{seg_idx+1}] {start_time:.2f}s-{end_time:.2f}s -> "
                        f"!!! 未匹配 !!!"
                    )
                    self.logger.warning(
                        f"      > 实际相似度: {closest_sim:.1f}% (要求 >= {self.min_similarity}%) (d={best_dist})"
                    )
                    self.logger.warning(
                        f"      > 最佳猜测: {closest_img} (可能是同一页，如果是，可执行时加上 --sim {closest_sim - 1:.1f} 来降低要求)"
                    )
                    # 为防止因单次卡死导致后续也失效，适度前推游标
                    current_manga_idx = min(len(self._manga_images) - 1, best_idx + 1)
        
        merged = self._merge_segments(segments, video_info)
        self.logger.info(f"  最终片段: {len(merged)}")
        return merged
    
    def _merge_segments(self, segments: list[TimeSegment], video_info: VideoInfo) -> list[TimeSegment]:
        if not segments:
            return segments
        
        merged: list[TimeSegment] = [segments[0]]
        
        for seg in segments[1:]:
            last = merged[-1]
            if seg.is_solid_color and last.is_solid_color and seg.solid_color == last.solid_color:
                last.end_time = seg.end_time
            elif not seg.is_solid_color and not last.is_solid_color and seg.manga_index == last.manga_index:
                last.end_time = seg.end_time
            else:
                merged.append(seg)
        
        if merged:
            merged[-1].end_time = video_info.duration
        
        return merged
    
    def _compose_video(
        self,
        segments: list[TimeSegment],
        video_info: VideoInfo,
        use_original_size: bool = True
    ) -> Path:
        """
        合成视频
        
        use_original_size=True: 使用最常见的漫画尺寸
        use_original_size=False: 使用视频尺寸
        """
        size_type = "original_size" if use_original_size else "video_size"
        output_path = self._get_output_filename(size_type)
        
        self.logger.info(f"\n  生成 {size_type} 版本...")
        
        # 确定输出尺寸
        if use_original_size:
            if self._common_size:
                out_w, out_h = self._common_size
            else:
                out_w, out_h = video_info.width, video_info.height
            # 确保偶数
            out_w = out_w if out_w % 2 == 0 else out_w + 1
            out_h = out_h if out_h % 2 == 0 else out_h + 1
        else:
            out_w, out_h = video_info.width, video_info.height
        
        self.logger.info(f"  输出尺寸: {out_w}x{out_h}")
        
        temp_dir = Path(tempfile.mkdtemp(prefix="manga_compose_"))
        compose_start = time.perf_counter()
        
        try:
            segment_videos: list[Path] = []
            encoder_args = self._get_encoder_args()
            
            total_encode_time = 0.0
            
            for i, seg in enumerate(segments):
                check_interrupted()
                seg_start = time.perf_counter()
                
                segment_video = temp_dir / f"seg_{i:04d}.mp4"
                
                if seg.is_solid_color:
                    # 纯色帧
                    color_hex = seg.color_hex.lstrip('#')
                    cmd = [
                        "ffmpeg", "-y", "-v", "warning",
                        "-f", "lavfi",
                        "-i", f"color=0x{color_hex}:s={out_w}x{out_h}:r={video_info.fps}:d={seg.duration}",
                        "-vf", "format=yuv420p",
                        *encoder_args,
                        str(segment_video)
                    ]
                    subprocess.run(cmd, check=True)
                    segment_videos.append(segment_video)
                    
                    seg_elapsed = time.perf_counter() - seg_start
                    total_encode_time += seg_elapsed
                    
                    self.logger.info(
                        f"  [{i+1:02d}/{len(segments)}] 纯色 {seg.color_hex:<10} "
                        f"| {seg.start_time:>7.2f}s - {seg.end_time:>7.2f}s "
                        f"| 时长: {seg.duration:>5.1f}s "
                        f"| 编码: {seg_elapsed:.2f}s"
                    )
                else:
                    if seg.manga_index == -1 or not seg.manga_path:
                        # 对于未匹配帧，使用黑色背景代替
                        cmd = [
                            "ffmpeg", "-y", "-v", "warning",
                            "-f", "lavfi",
                            "-i", f"color=black:s={out_w}x{out_h}:r={video_info.fps}:d={seg.duration}",
                            "-vf", "format=yuv420p",
                            *encoder_args,
                            str(segment_video)
                        ]
                        subprocess.run(cmd, check=True)
                        segment_videos.append(segment_video)
                        
                        seg_elapsed = time.perf_counter() - seg_start
                        total_encode_time += seg_elapsed
                        
                        self.logger.info(
                            f"  [{i+1:02d}/{len(segments)}] {'[未匹配, 用黑屏替代]':<20} "
                            f"| {seg.start_time:>7.2f}s - {seg.end_time:>7.2f}s "
                            f"| 时长: {seg.duration:>5.1f}s "
                            f"| 编码: {seg_elapsed:.2f}s"
                        )
                        continue

                    # 漫画帧
                    manga_size = self._manga_sizes.get(seg.manga_index, (out_w, out_h))
                    m_w, m_h = manga_size
                    
                    # 判断是否需要居中（横图在竖屏中）
                    if seg.is_horizontal:
                        # 横图：缩放到输出宽度，然后上下黑边居中
                        # 计算缩放后的高度，保持宽高比
                        scale_ratio = out_w / m_w
                        scaled_h = int(m_h * scale_ratio)
                        scaled_h = scaled_h if scaled_h % 2 == 0 else scaled_h + 1
                        
                        # 使用pad添加黑边居中
                        filter_complex = (
                            f"[1:v]scale={out_w}:{scaled_h}[scaled];"
                            f"[0:v][scaled]overlay=(W-w)/2:(H-h)/2,format=yuv420p"
                        )
                        
                        cmd = [
                            "ffmpeg", "-y", "-v", "warning",
                            "-f", "lavfi",
                            "-i", f"color=black:s={out_w}x{out_h}:r={video_info.fps}:d={seg.duration}",
                            "-i", str(seg.manga_path),
                            "-filter_complex", filter_complex,
                            *encoder_args,
                            str(segment_video)
                        ]
                    else:
                        # 竖图或其他：直接缩放到输出尺寸
                        cmd = [
                            "ffmpeg", "-y", "-v", "warning",
                            "-f", "lavfi",
                            "-i", f"color=black:s={out_w}x{out_h}:r={video_info.fps}:d={seg.duration}",
                            "-i", str(seg.manga_path),
                            "-filter_complex", f"[1:v]scale={out_w}:{out_h}[img];[0:v][img]overlay=0:0,format=yuv420p",
                            *encoder_args,
                            str(segment_video)
                        ]
                    
                    subprocess.run(cmd, check=True)
                    segment_videos.append(segment_video)
                    
                    seg_elapsed = time.perf_counter() - seg_start
                    total_encode_time += seg_elapsed
                    
                    h_marker = " [横]" if seg.is_horizontal else ""
                    self.logger.info(
                        f"  [{i+1:02d}/{len(segments)}] {seg.manga_path.name:<20}{h_marker} "
                        f"| {seg.start_time:>7.2f}s - {seg.end_time:>7.2f}s "
                        f"| 时长: {seg.duration:>5.1f}s "
                        f"| 编码: {seg_elapsed:.2f}s"
                    )
            
            check_interrupted()
            concat_file = temp_dir / "concat.txt"
            with open(concat_file, "w", encoding="utf-8") as f:
                for v in segment_videos:
                    f.write(f"file '{v}'\n")
            
            self.logger.info("  合并片段...")
            merge_start = time.perf_counter()
            merged = temp_dir / "merged.mp4"
            cmd = [
                "ffmpeg", "-y", "-v", "warning",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_file),
                "-c", "copy",
                str(merged)
            ]
            subprocess.run(cmd, check=True)
            merge_elapsed = time.perf_counter() - merge_start
            
            check_interrupted()
            self.logger.info("  添加音轨...")
            audio_start = time.perf_counter()
            cmd = [
                "ffmpeg", "-y", "-v", "warning",
                "-i", str(merged),
                "-i", str(self.video_path),
                "-c:v", "copy", "-c:a", "aac",
                "-map", "0:v:0", "-map", "1:a:0",
                "-shortest",
                str(output_path)
            ]
            subprocess.run(cmd, check=True)
            audio_elapsed = time.perf_counter() - audio_start
            
            compose_elapsed = time.perf_counter() - compose_start
            
            self.logger.info(f"\n  --- {size_type} 统计 ---")
            self.logger.info(f"  片段编码总耗时: {format_time(total_encode_time)}")
            self.logger.info(f"  合并耗时: {format_time(merge_elapsed)}")
            self.logger.info(f"  音轨耗时: {format_time(audio_elapsed)}")
            self.logger.info(f"  本版本总耗时: {format_time(compose_elapsed)}")
            self.logger.info(f"  [OK] {output_path}")
            
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
        
        return output_path


def main() -> None:
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(
        description="漫画视频图片替换工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python replace_manga.py -v video.mp4 -m ./manga_dir
  python replace_manga.py -v video.mp4 -m ./manga_dir --gpu
  python replace_manga.py -v video.mp4 -m ./manga_dir --size video
  python replace_manga.py -v video.mp4 -m ./manga_dir --force-order --gpu
"""
    )
    parser.add_argument("--video", "-v", type=str, required=True, help="视频文件路径")
    parser.add_argument("--manga", "-m", type=str, required=True, help="漫画图片目录")
    parser.add_argument("--output", "-o", type=str, help="输出目录 (默认: 视频所在目录)")
    parser.add_argument("--gpu", action="store_true", help="使用GPU编码 (默认使用CPU)")
    parser.add_argument("--fps", type=float, default=2.0, help="采样帧率 (默认: 2.0)")
    parser.add_argument("--workers", type=int, default=8, help="线程数 (默认: 8)")
    parser.add_argument("--sim", type=float, default=85.0, help="最低相似度百分比 (默认: 85.0)")
    parser.add_argument(
        "--size", "-s",
        type=str,
        choices=["both", "video", "original"],
        default="both",
        help="输出尺寸: both=两个版本(默认), video=视频尺寸, original=原图尺寸"
    )
    parser.add_argument(
        "--force-order",
        action="store_true",
        help="强制按漫画目录顺序匹配，跳过特征匹配（适用于视频有黑边导致匹配失败的情况）"
    )
    
    args = parser.parse_args()
    
    video_path = Path(args.video)
    manga_dir = Path(args.manga)
    output_dir = Path(args.output) if args.output else video_path.parent / "output"
    
    if not video_path.exists():
        print(f"错误: 视频文件不存在: {video_path}")
        sys.exit(1)
    if not manga_dir.exists():
        print(f"错误: 漫画目录不存在: {manga_dir}")
        sys.exit(1)
    
    try:
        replacer = MangaVideoReplacer(
            video_path=video_path,
            manga_dir=manga_dir,
            output_dir=output_dir,
            sample_fps=args.fps,
            use_gpu=args.gpu,
            max_workers=args.workers,
            output_mode=args.size,
            min_similarity=args.sim,
            force_order=args.force_order,
        )
        
        replacer.run()
    except KeyboardInterrupt:
        print("\n程序已终止")
        sys.exit(1)


if __name__ == "__main__":
    main()
