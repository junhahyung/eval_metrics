import torch
import os
import math
import torch.nn.functional as F
import numpy as np
import einops
from tqdm import tqdm
import glob
import cv2
from torch.utils.data import Dataset, DataLoader

def load_i3d_pretrained(device=torch.device('cpu')):
    i3D_WEIGHTS_URL = "https://onedrive.live.com/download?cid=78EEF3EB6AE7DBCB&resid=78EEF3EB6AE7DBCB%21199&authkey=AApKdFHPXzWLNyI"
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'i3d_pretrained_400.pt')
    print(filepath)
    if not os.path.exists(filepath):
        print(f"preparing for download {i3D_WEIGHTS_URL}, you can download it by yourself.")
        os.system(f"wget {i3D_WEIGHTS_URL} -O {filepath}")
    from pytorch_i3d import InceptionI3d
    i3d = InceptionI3d(400, in_channels=3).eval().to(device)
    i3d.load_state_dict(torch.load(filepath, map_location=device))
    i3d = torch.nn.DataParallel(i3d)
    return i3d

def preprocess_single(video, resolution, sequence_length=None):
    # video: THWC, {0, ..., 255}
    video = video.permute(0, 3, 1, 2).float() / 255. # TCHW
    t, c, h, w = video.shape

    # temporal crop
    if sequence_length is not None:
        assert sequence_length <= t
        video = video[:sequence_length]

    # scale shorter side to resolution
    scale = resolution / min(h, w)
    if h < w:
        target_size = (resolution, math.ceil(w * scale))
    else:
        target_size = (math.ceil(h * scale), resolution)
    video = F.interpolate(video, size=target_size, mode='bilinear',
                          align_corners=False)

    # center crop
    t, c, h, w = video.shape
    w_start = (w - resolution) // 2
    h_start = (h - resolution) // 2
    video = video[:, :, h_start:h_start + resolution, w_start:w_start + resolution]
    video = video.permute(1, 0, 2, 3).contiguous() # CTHW

    video -= 0.5

    return video

def preprocess(videos, target_resolution=224):
    # we should tras videos in [0-1] [b c t h w] as th.float 
    # -> videos in {0, ..., 255} [b t h w c] as np.uint8 array
    videos = (videos*255).numpy().astype(np.uint8)

    b, t, h, w, c = videos.shape
    videos = torch.from_numpy(videos)
    videos = torch.stack([preprocess_single(video, target_resolution) for video in videos])
    return videos * 2 # [-0.5, 0.5] -> [-1, 1]

def get_fvd_logits(videos, i3d, device):
    videos = preprocess(videos)
    embeddings = get_logits(i3d, videos, device)
    return embeddings

# https://github.com/tensorflow/gan/blob/de4b8da3853058ea380a6152bd3bd454013bf619/tensorflow_gan/python/eval/classifier_metrics.py#L161
def _symmetric_matrix_square_root(mat, eps=1e-10):
    u, s, v = torch.svd(mat)
    si = torch.where(s < eps, s, torch.sqrt(s))
    return torch.matmul(torch.matmul(u, torch.diag(si)), v.t())

# https://github.com/tensorflow/gan/blob/de4b8da3853058ea380a6152bd3bd454013bf619/tensorflow_gan/python/eval/classifier_metrics.py#L400
def trace_sqrt_product(sigma, sigma_v):
    sqrt_sigma = _symmetric_matrix_square_root(sigma)
    sqrt_a_sigmav_a = torch.matmul(sqrt_sigma, torch.matmul(sigma_v, sqrt_sigma))
    return torch.trace(_symmetric_matrix_square_root(sqrt_a_sigmav_a))

# https://discuss.pytorch.org/t/covariance-and-gradient-support/16217/2
def cov(m, rowvar=False):
    '''Estimate a covariance matrix given data.
    Covariance indicates the level to which two variables vary together.
    If we examine N-dimensional samples, `X = [x_1, x_2, ... x_N]^T`,
    then the covariance matrix element `C_{ij}` is the covariance of
    `x_i` and `x_j`. The element `C_{ii}` is the variance of `x_i`.
    Args:
        m: A 1-D or 2-D array containing multiple variables and observations.
            Each row of `m` represents a variable, and each column a single
            observation of all those variables.
        rowvar: If `rowvar` is True, then each row represents a
            variable, with observations in the columns. Otherwise, the
            relationship is transposed: each column represents a variable,
            while the rows contain observations.
    Returns:
        The covariance matrix of the variables.
    '''
    if m.dim() > 2:
        raise ValueError('m has more than 2 dimensions')
    if m.dim() < 2:
        m = m.view(1, -1)
    if not rowvar and m.size(0) != 1:
        m = m.t()

    fact = 1.0 / (m.size(1) - 1) # unbiased estimate
    m -= torch.mean(m, dim=1, keepdim=True)
    mt = m.t()  # if complex: mt = m.t().conj()
    return fact * m.matmul(mt).squeeze()


def frechet_distance(x1, x2):
    x1 = x1.flatten(start_dim=1)
    x2 = x2.flatten(start_dim=1)
    m, m_w = x1.mean(dim=0), x2.mean(dim=0)
    sigma, sigma_w = cov(x1, rowvar=False), cov(x2, rowvar=False)
    mean = torch.sum((m - m_w) ** 2)
    if x1.shape[0]>1:
        sqrt_trace_component = trace_sqrt_product(sigma, sigma_w)
        trace = torch.trace(sigma + sigma_w) - 2.0 * sqrt_trace_component
        fd = trace + mean
    else:
        fd = np.real(mean)
    return float(fd)


def get_logits(i3d, videos, device):
    # assert videos.shape[0] % 16 == 0
    with torch.no_grad():
        # logits = []
        # for i in range(0, videos.shape[0], bs):
        #     batch = videos[i:i + bs].to(device)
        #     # logits.append(i3d.module.extract_features(batch)) # wrong
        #     logits.append(i3d(batch)) # right
        # logits = torch.cat(logits, dim=0)
        logits = i3d(videos.to(device))
        return logits




def load_video_from_file(file_path):
    """Load a single video file and return as tensor."""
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
    
    # Stack frames: [T, H, W, C]
    video = torch.stack(frames)
    return video


class VideoDataset(Dataset):
    """Dataset class for loading video pairs."""
    
    def __init__(self, original_folder, reconstructed_folder):
        # Find all MP4 files recursively
        self.original_files = sorted(glob.glob(os.path.join(original_folder, '**', '*.mp4'), recursive=True))
        self.reconstructed_files = sorted(glob.glob(os.path.join(reconstructed_folder, '**', '*.mp4'), recursive=True))
        
        assert len(self.original_files) == len(self.reconstructed_files), \
            f"Mismatch in number of videos: {len(self.original_files)} vs {len(self.reconstructed_files)}"
        
        print(f"Found {len(self.original_files)} video pairs")
        
    def __len__(self):
        return len(self.original_files)
    
    def __getitem__(self, idx):
        original_video = load_video_from_file(self.original_files[idx])
        reconstructed_video = load_video_from_file(self.reconstructed_files[idx])
        
        # Ensure both videos have same dimensions by cropping to minimum
        min_frames = min(original_video.shape[0], reconstructed_video.shape[0])
        min_height = min(original_video.shape[1], reconstructed_video.shape[1])
        min_width = min(original_video.shape[2], reconstructed_video.shape[2])
        
        original_video = original_video[:min_frames, :min_height, :min_width, :]
        reconstructed_video = reconstructed_video[:min_frames, :min_height, :min_width, :]
        
        return {
            'original': original_video,  # [T, H, W, C]
            'reconstructed': reconstructed_video  # [T, H, W, C]
        }

def trans(x):
    # if greyscale images add channel
    if x.shape[-3] == 1:
        x = x.repeat(1, 1, 3, 1, 1)

    # permute BTCHW -> BCTHW
    x = x.permute(0, 2, 1, 3, 4) 

    return x

def calculate_fvd_from_folders(original_folder, reconstructed_folder, device, batch_size=4, method='videogpt'):
    """Calculate FVD between videos in two folders using DataLoader for memory efficiency."""
    
    # Create dataset and dataloader
    dataset = VideoDataset(original_folder, reconstructed_folder)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8)
    
    # Load I3D model
    i3d = load_i3d_pretrained(device=device)
    
    # Collect features from all videos
    all_original_features = []
    all_reconstructed_features = []
    
    print("Extracting features from all video pairs...")
    
    for batch in tqdm(dataloader, desc="Processing batches"):
        original_batch = batch['original']  # [B, T, H, W, C]
        reconstructed_batch = batch['reconstructed']  # [B, T, H, W, C]
        
        # Extract features for each video in batch
        orig_video = original_batch
        recon_video = reconstructed_batch
        
        # Get features using the existing method
        orig_features = get_fvd_logits(orig_video, i3d=i3d, device=device)
        recon_features = get_fvd_logits(recon_video, i3d=i3d, device=device)
        
        all_original_features.append(orig_features)
        all_reconstructed_features.append(recon_features)
    
    # Concatenate all features
    all_original_features = torch.cat(all_original_features, dim=0)
    all_reconstructed_features = torch.cat(all_reconstructed_features, dim=0)

    print("all_original_features.shape, all_reconstructed_features.shape")
    print(all_original_features.shape, all_reconstructed_features.shape)
    
    # Calculate FVD for different clip lengths
    fvd_results = {}
    
    # Get video dimensions from first sample
    sample_video = dataset[0]['original']
    max_frames = sample_video.shape[0]
    
    print("Calculating FVD...")
    
    # Calculate FVD once
    fvd_score = frechet_distance(all_original_features, all_reconstructed_features)
    fvd_results = {max_frames: fvd_score}
    
    result = {
        "value": fvd_results,
        "video_setting": (len(dataset), sample_video.shape[2], sample_video.shape[0], sample_video.shape[1], sample_video.shape[2]),
        "video_setting_name": "batch_size, channel, time, height, width",
    }
    
    return result

def calculate_fvd(videos1, videos2, device, method='videogpt'):
    """Calculate FVD between two sets of videos.
    
    Args:
        videos1: Tensor of shape [B, T, H, W, C] with values in [0, 1]
        videos2: Tensor of shape [B, T, H, W, C] with values in [0, 1]
        device: Device to run on
        method: 'styleganv' or 'videogpt'
    """
    
    if method == 'videogpt':
        # Use local functions defined in this file
        get_fvd_feats = get_fvd_logits
    else:
        raise ValueError(f"Unknown method: {method}")

    print("calculate_fvd...")

    # videos [batch_size, timestamps, channel, h, w]
    
    assert videos1.shape == videos2.shape

    i3d = load_i3d_pretrained(device=device)
    fvd_results = []

    # support grayscale input, if grayscale -> channel*3
    # BTCHW -> BCTHW
    # videos -> [batch_size, channel, timestamps, h, w]

    videos1 = trans(videos1)
    videos2 = trans(videos2)

    fvd_results = {}

    # for calculate FVD, each clip_timestamp must >= 10
    for clip_timestamp in tqdm(range(10, videos1.shape[-3]+1)):
       
        # get a video clip
        # videos_clip [batch_size, channel, timestamps[:clip], h, w]
        videos_clip1 = videos1[:, :, : clip_timestamp]
        videos_clip2 = videos2[:, :, : clip_timestamp]

        # get FVD features
        feats1 = get_fvd_feats(videos_clip1, i3d=i3d, device=device)
        feats2 = get_fvd_feats(videos_clip2, i3d=i3d, device=device)
      
        # calculate FVD when timestamps[:clip]
        fvd_results[clip_timestamp] = frechet_distance(feats1, feats2)

    result = {
        "value": fvd_results,
        "video_setting": videos1.shape,
        "video_setting_name": "batch_size, channel, time, heigth, width",
    }

    return result


def main():
    """Main function to calculate FVD from spatial folder."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Calculate FVD from video folders')
    parser.add_argument('--original_path', type=str, required=True, help='Path to original videos folder')
    parser.add_argument('--reconstructed_path', type=str, required=True, help='Path to reconstructed videos folder')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for processing videos')
    parser.add_argument('--method', type=str, default='videogpt', choices=['videogpt'], help='FVD calculation method')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    # Calculate FVD
    result = calculate_fvd_from_folders(
        args.original_path, 
        args.reconstructed_path, 
        device,
        batch_size=args.batch_size,
        method=args.method
    )
    
    print("\n" + "="*50)
    print("FVD RESULTS")
    print("="*50)
    
    for clip_length, fvd_score in result["value"].items():
        print(f"Clip length {clip_length:2d}: FVD = {fvd_score:.4f}")
    
    print(f"\nVideo settings: {result['video_setting']}")
    print(f"Setting description: {result['video_setting_name']}")
    print("="*50)


if __name__ == "__main__":
    main()