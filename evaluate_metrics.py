import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm
from typing import Optional, Tuple, List
import lpips
from torchvision import transforms
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance
from scipy import linalg


def compute_psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute PSNR between two tensors.
    Args:
        x: Original tensor [B, C, H, W] or [B, C, T, H, W]
        y: Reconstructed tensor [B, C, H, W] or [B, C, T, H, W]
    Returns:
        PSNR value
    """
    if x.dim() == 5:
        x = rearrange(x, "b c t h w -> (b t) c h w")
        assert y.dim() == 5
        y = rearrange(y, "b c t h w -> (b t) c h w")
    
    EPS = 1e-8
    mse = torch.mean((x - y) ** 2, dim=[1, 2, 3])
    psnr = -10 * torch.log10(mse + EPS)
    return psnr.mean(dim=0)


def compute_ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute SSIM between two tensors.
    Args:
        x: Original tensor [B, C, H, W] or [B, C, T, H, W]
        y: Reconstructed tensor [B, C, H, W] or [B, C, T, H, W]
    Returns:
        SSIM value
    """
    if x.dim() == 5:
        x = rearrange(x, "b c t h w -> (b t) c h w")
        assert y.dim() == 5
        y = rearrange(y, "b c t h w -> (b t) c h w")
    
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(x.device)
    return ssim_metric(x, y)






class MetricsEvaluator:
    """
    Complete metrics evaluator for video/image reconstruction quality.
    """
    def __init__(self, device='cuda'):
        self.device = device
        
        # Initialize LPIPS
        self.lpips = lpips.LPIPS(net='alex').to(device).eval()
        
        # Initialize PSNR metric
        self.psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
        
        # Initialize SSIM metric
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    
    def evaluate_batch(
        self,
        original: torch.Tensor,
        reconstructed: torch.Tensor
    ) -> dict:
        """
        Evaluate a batch of original vs reconstructed videos/images.
        Args:
            original: Original tensor [B, C, H, W] or [B, C, T, H, W]
            reconstructed: Reconstructed tensor [B, C, H, W] or [B, C, T, H, W]
        Returns:
            Dictionary with metric values (excludes FVD - computed separately)
        """
        metrics = {}
        
        # Ensure tensors are in [0, 1] range
        if original.min() < 0 or original.max() > 1:
            print("Warning: Original tensor not in [0, 1] range. Normalizing...")
            original = (original + 1) / 2 if original.min() >= -1 else original.clamp(0, 1)
        
        if reconstructed.min() < 0 or reconstructed.max() > 1:
            print("Warning: Reconstructed tensor not in [0, 1] range. Normalizing...")
            reconstructed = (reconstructed + 1) / 2 if reconstructed.min() >= -1 else reconstructed.clamp(0, 1)
        
        is_video = original.dim() == 5
        
        # Handle video data
        if is_video:
            orig_frames = rearrange(original, "b c t h w -> (b t) c h w")
            recon_frames = rearrange(reconstructed, "b c t h w -> (b t) c h w")
        else:
            orig_frames = original
            recon_frames = reconstructed
        
        # Compute PSNR
        psnr = compute_psnr(orig_frames, recon_frames)
        metrics['psnr'] = psnr.item()
        
        # Compute SSIM
        ssim = compute_ssim(orig_frames, recon_frames)
        metrics['ssim'] = ssim.item()
        
        # Compute LPIPS
        # LPIPS expects values in [-1, 1]
        orig_lpips = orig_frames * 2 - 1
        recon_lpips = recon_frames * 2 - 1
        
        lpips_values = []
        # Process in smaller batches for LPIPS to avoid OOM
        batch_size = 32
        for i in range(0, orig_frames.shape[0], batch_size):
            end_idx = min(i + batch_size, orig_frames.shape[0])
            lpips_val = self.lpips(
                orig_lpips[i:end_idx],
                recon_lpips[i:end_idx]
            ).mean()
            lpips_values.append(lpips_val.item())
        
        metrics['lpips'] = np.mean(lpips_values)
        
        return metrics
    
    def evaluate_dataset(
        self,
        dataloader: torch.utils.data.DataLoader,
        model: Optional[nn.Module] = None,
        verbose: bool = True
    ) -> dict:
        """
        Evaluate metrics on entire dataset.
        Args:
            dataloader: DataLoader providing original data
            model: Optional model to generate reconstructions
            verbose: Whether to show progress bar
        Returns:
            Dictionary with aggregated metrics
        """
        all_metrics = {
            'psnr': [],
            'ssim': [],
            'lpips': [],
        }
        if self.use_fvd:
            all_metrics['fvd'] = []
        
        iterator = tqdm(dataloader) if verbose else dataloader
        
        with torch.no_grad():
            for batch in iterator:
                if isinstance(batch, dict):
                    original = batch.get('original', batch.get('input', batch.get('jpg')))
                else:
                    original = batch
                
                original = original.to(self.device)
                
                # Get reconstruction
                if model is not None:
                    _, reconstructed, _ = model(original)
                    reconstructed = reconstructed.clamp(-1, 1)
                    # Normalize to [0, 1] if needed
                    if reconstructed.min() < 0:
                        reconstructed = (reconstructed + 1) / 2
                else:
                    # Assume dataloader provides both original and reconstructed
                    reconstructed = batch.get('reconstructed', batch.get('output'))
                    if reconstructed is None:
                        raise ValueError("No reconstructed data provided and no model given")
                    reconstructed = reconstructed.to(self.device)
                
                # Ensure both are in [0, 1]
                if original.min() < 0:
                    original = (original + 1) / 2
                
                # Compute metrics for this batch
                batch_metrics = self.evaluate_batch(
                    original,
                    reconstructed,
                    compute_fvd=(len(all_metrics.get('fvd', [])) < 10)  # Compute FVD for first 10 batches
                )
                
                # Accumulate metrics
                for key, value in batch_metrics.items():
                    if key in all_metrics:
                        all_metrics[key].append(value)
                
                if verbose:
                    iterator.set_description(
                        f"PSNR: {np.mean(all_metrics['psnr']):.2f}, "
                        f"SSIM: {np.mean(all_metrics['ssim']):.3f}, "
                        f"LPIPS: {np.mean(all_metrics['lpips']):.3f}"
                    )
        
        # Aggregate metrics
        final_metrics = {}
        for key, values in all_metrics.items():
            if len(values) > 0:
                final_metrics[f'{key}_mean'] = np.mean(values)
                final_metrics[f'{key}_std'] = np.std(values)
        
        return final_metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate reconstruction metrics')
    
    parser.add_argument(
        '--original_path',
        type=str,
        required=True,
        help='Path to original data (numpy file or directory)'
    )
    parser.add_argument(
        '--reconstructed_path',
        type=str,
        required=True,
        help='Path to reconstructed data (numpy file or directory)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=4,
        help='Batch size for evaluation'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use for evaluation'
    )
    parser.add_argument(
        '--data_format',
        type=str,
        choices=['npy', 'pt', 'folder'],
        default='npy',
        help='Format of the input data'
    )
    
    args = parser.parse_args()
    
    # Load data based on format
    if args.data_format == 'npy':
        original = torch.from_numpy(np.load(args.original_path)).float()
        reconstructed = torch.from_numpy(np.load(args.reconstructed_path)).float()
    elif args.data_format == 'pt':
        original = torch.load(args.original_path)
        reconstructed = torch.load(args.reconstructed_path)
    else:  # folder format
        # Load all video/tensor files from folders
        import glob
        import cv2
        
        # Look for MP4 files recursively
        orig_files = sorted(glob.glob(os.path.join(args.original_path, '**', '*.mp4'), recursive=True))
        recon_files = sorted(glob.glob(os.path.join(args.reconstructed_path, '**', '*.mp4'), recursive=True))
        
        if len(orig_files) != len(recon_files):
            raise ValueError(f"Mismatch in number of files: {len(orig_files)} vs {len(recon_files)}")
        
        def load_video_file(file_path):
            # Load MP4 video file
            cap = cv2.VideoCapture(file_path)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # Convert BGR to RGB and normalize to [0, 1]
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = torch.from_numpy(frame).float() / 255.0
                frames.append(frame)
            cap.release()
            
            if len(frames) == 0:
                raise ValueError(f"No frames loaded from {file_path}")
            
            # Stack frames: [T, H, W, C] -> [C, T, H, W]
            video = torch.stack(frames).permute(3, 0, 1, 2)
            return video
        
        original_list, reconstructed_list = [], []
        print(f"Loading {len(orig_files)} files...")
        
        for orig_file, recon_file in tqdm(zip(orig_files, recon_files), desc="Loading files"):
            orig_data = load_video_file(orig_file)
            recon_data = load_video_file(recon_file)
            
            original_list.append(orig_data)
            reconstructed_list.append(recon_data)
        
        original = torch.stack(original_list)
        reconstructed = torch.stack(reconstructed_list)
    
    # Ensure tensors have batch dimension
    if original.dim() == 3:  # C, H, W
        original = original.unsqueeze(0)
        reconstructed = reconstructed.unsqueeze(0)
    elif original.dim() == 4 and original.shape[0] == 3:  # C, T, H, W
        original = original.unsqueeze(0)
        reconstructed = reconstructed.unsqueeze(0)
    
    # Initialize evaluator
    evaluator = MetricsEvaluator(device=args.device)
    
    all_metrics = {
        'psnr': [],
        'ssim': [],
        'lpips': [],
        'fid': []
    }
    
    # Now compute other metrics in batches
    print("Computing PSNR, SSIM, LPIPS...")
    n_samples = original.shape[0]
    
    for i in tqdm(range(0, n_samples, args.batch_size), desc="Computing metrics"):
        end_idx = min(i + args.batch_size, n_samples)
        
        orig_batch = original[i:end_idx].to(args.device)
        recon_batch = reconstructed[i:end_idx].to(args.device)
        
        batch_metrics = evaluator.evaluate_batch(orig_batch, recon_batch)
        
        for key, value in batch_metrics.items():
            if key in all_metrics:
                all_metrics[key].append(value)
    
    # Compute FID on entire dataset using standard TorchMetrics implementation
    print("Computing FID on entire dataset...")
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid_metric = FrechetInceptionDistance(normalize=True).to(args.device)
    
    # Prepare data for FID (needs to be uint8 images in [0, 255])
    if original.dim() == 5:  # Video data
        orig_frames = rearrange(original, "b c t h w -> (b t) c h w")
        recon_frames = rearrange(reconstructed, "b c t h w -> (b t) c h w")
    else:  # Image data
        orig_frames = original
        recon_frames = reconstructed
    
    # Process FID in batches to avoid OOM
    batch_size_fid = args.batch_size * 16 if original.dim() == 5 else args.batch_size
    
    for i in range(0, orig_frames.shape[0], batch_size_fid):
        end_idx = min(i + batch_size_fid, orig_frames.shape[0])
        
        # Convert to uint8 for FID
        orig_batch = (orig_frames[i:end_idx].clamp(0, 1) * 255).to(torch.uint8)
        recon_batch = (recon_frames[i:end_idx].clamp(0, 1) * 255).to(torch.uint8)
        
        # Update FID metric
        fid_metric.update(orig_batch.to(args.device), real=True)
        fid_metric.update(recon_batch.to(args.device), real=False)
    
    fid_score = fid_metric.compute().item()
    all_metrics['fid'] = [fid_score]
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    for metric_name, values in all_metrics.items():
        if len(values) > 0:
            if metric_name in ['fid']:
                # FID is single value for entire dataset
                print(f"{metric_name.upper():6s}: {values[0]:.4f}")
            else:
                # PSNR, SSIM, LPIPS are averaged across batches
                mean_val = np.mean(values)
                std_val = np.std(values) if len(values) > 1 else 0
                print(f"{metric_name.upper():6s}: {mean_val:.4f} ± {std_val:.4f}")
    
    print("="*50)


if __name__ == "__main__":
    main()