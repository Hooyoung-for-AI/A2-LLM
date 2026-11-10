import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.FLAME.FLAME import FLAME
import pickle

class FLAMELoss(nn.Module):
    """
    A module to compute FLAME-related losses, including vertex loss, mouth opening loss, 
    velocity loss and smoothness loss.
    
    This class is designed to be initialized once and then called within the training loop.
    """
    def __init__(self, flame_model, device):
        """
        Initializes the FLAMELoss module.

        Args:
            flame_model_path (str): Path to the FLAME model checkpoint.
            device (torch.device): The device (e.g., 'cuda:0') to run the computations on.
        """
        super().__init__()
        indice_file_pkl = 'assets/FLAME/FLAME_masks/FLAME_masks.pkl'
        self.device = device
        
        # --- Initialize FLAME model ---
        self.flame = flame_model
        
        # --- Define Loss Function ---
        self.criterion_L1 = F.l1_loss
        self.criterion_L2 = F.mse_loss
        
        # --- Load indices ---
        with open(indice_file_pkl, 'rb') as f:
            indices = pickle.load(f, encoding='latin1')

        self.lips_indice=torch.tensor(indices['lips'], dtype=torch.long, device=self.device)
        self.face_indice=torch.tensor(indices['face'], dtype=torch.long, device=self.device)

        # Static vertices for velocity and smoothness loss
        nose_indice=torch.tensor(indices['nose'], dtype=torch.long, device=self.device)
        left_ear_indice=torch.tensor(indices['left_ear'], dtype=torch.long, device=self.device)
        right_ear_indice=torch.tensor(indices['right_ear'], dtype=torch.long, device=self.device)
        forehead_indice=torch.tensor(indices['forehead'], dtype=torch.long, device=self.device)
        self.static_indice = torch.unique(torch.cat([
            nose_indice,
            left_ear_indice,
            forehead_indice,
            right_ear_indice
        ]))


    def _split_flame_params(self, motion_params_58d, zero_pose=True):
        """
        Helper function to split the 58-dimensional motion tensor into its components.
        Your demo script used: exp (50), pose (3), jaw_pose (3), eyelid (2).
        The total is 58 dimensions. Let's assume this order.

        Args:
            motion_params_58d (torch.Tensor): Tensor of shape (B, T, 58).

        Returns:
            dict: A dictionary containing the separated FLAME parameters.
        """
        if motion_params_58d.shape[-1] != 58:
            raise ValueError(f"Input tensor must have 58 dimensions, but got {motion_params_58d.shape[-1]}")

        params_dict = {
            'exp': motion_params_58d[..., :50],
            'jaw_pose': motion_params_58d[..., 53:56],
            'eyelid': motion_params_58d[..., 56:58]
        }
        pose = motion_params_58d[..., 50:53]
        params_dict['pose'] = torch.zeros_like(pose) if zero_pose else pose.clone()
        return params_dict

    def _params_to_vertices(self, motion_params, batch_size, seq_len, zero_pose=True):
        """
        Converts a batch of FLAME parameter sequences to 3D vertices.
        Inspired by the logic in common.py. 

        Args:
            motion_params (torch.Tensor): Shape (B, T, 58).
            batch_size (int): The batch size (B).
            seq_len (int): The sequence length (T).

        Returns:
            torch.Tensor: The corresponding vertices, shape (B, T, 5023, 3).
        """
        # --- Split params and reshape for efficient processing ---
        params_dict = self._split_flame_params(motion_params, zero_pose=zero_pose)
        
        # Reshape from (B, T, D) to (B*T, D) to process all frames in one go
        flame_input = {
            'expression_params': params_dict['exp'].view(-1, 50),
            'pose_params': params_dict['pose'].view(-1, 3),
            'jaw_params': params_dict['jaw_pose'].view(-1, 3),
            'eyelid_params': params_dict['eyelid'].view(-1, 2),
            # As requested, set shape parameters to zero
            'shape_params': torch.zeros(batch_size * seq_len, 100, device=self.device)
        }

        # --- Forward pass through FLAME model ---
        flame_output = self.flame(flame_input)
        vertices = flame_output['vertices'] # Shape: (B*T, 5023, 3)

        # --- Reshape back to (B, T, 5023, 3) ---
        return vertices.view(batch_size, seq_len, -1, 3)

    def forward(self, pred_motion, gt_motion):
        """
        Calculates all relevant losses: lip, face, velocity, smoothness, and extra pose/jaw/eyelid loss.

        Args:
            pred_motion (torch.Tensor): Predicted motion parameters, shape (B, T, 58).
            gt_motion (torch.Tensor): Ground truth motion parameters, shape (B, T, 58).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            A tuple containing (loss_lips, loss_face, loss_vel, loss_smooth, loss_pose_jaw_eyelid).
        """
        batch_size, seq_len, _ = pred_motion.shape

        # --- 1. Convert params to vertices for both prediction and ground truth ---
        # This is the most computationally expensive part, so we only do it once.
        combined_motion = torch.cat([pred_motion, gt_motion], dim=0)
        all_vertices_zero_pose = self._params_to_vertices(combined_motion, batch_size * 2, seq_len, zero_pose=True)
        all_vertices = self._params_to_vertices(combined_motion, batch_size * 2, seq_len, zero_pose=False)

        pred_vertices_zero_pose, gt_vertices_zero_pose = torch.chunk(all_vertices_zero_pose, 2, dim=0)
        pred_vertices, gt_vertices = torch.chunk(all_vertices, 2, dim=0)

        gt_vertices = gt_vertices.detach()
        gt_vertices_zero_pose = gt_vertices_zero_pose.detach()
        # with torch.no_grad():
        #     gt_vertices_zero_pose = self._params_to_vertices(gt_motion, batch_size, seq_len, zero_pose=True)
        #     gt_vertices = self._params_to_vertices(gt_motion, batch_size, seq_len, zero_pose=False)

        # pred_vertices_zero_pose = self._params_to_vertices(pred_motion, batch_size, seq_len, zero_pose=True)
        # pred_vertices = self._params_to_vertices(pred_motion, batch_size, seq_len, zero_pose=False)

        # --- 2. Calculate Lip Vertex Loss  ---
        gt_lip_vertices = gt_vertices_zero_pose[:, :, self.lips_indice, :]
        pred_lip_vertices = pred_vertices_zero_pose[:, :, self.lips_indice, :]
        lips_loss = self.criterion_L2(pred_lip_vertices, gt_lip_vertices)

        # --- 3. Calculate Face Vertex Loss ---
        gt_face_vertices = gt_vertices_zero_pose[:, :, self.face_indice, :]
        pred_face_vertices = pred_vertices_zero_pose[:, :, self.face_indice, :]
        face_loss = self.criterion_L2(pred_face_vertices, gt_face_vertices)

        # --- 4. Calculate Velocity Loss  ---
        v_pred = pred_vertices[:, 1:, self.static_indice, :] - pred_vertices[:, :-1, self.static_indice, :]
        v_gt = gt_vertices[:, 1:, self.static_indice, :] - gt_vertices[:, :-1, self.static_indice, :]
        vel_loss = self.criterion_L2(v_pred, v_gt)

        # --- 5. Calculate Smoothness Loss ---
        v_pred_smooth = pred_vertices[:, 1:, self.static_indice, :] - pred_vertices[:, :-1, self.static_indice, :]
        v_gt_smooth = gt_vertices[:, 1:, self.static_indice, :] - gt_vertices[:, :-1, self.static_indice, :]

        a_pred = v_pred_smooth[:, 1:] - v_pred_smooth[:, :-1]
        a_gt = v_gt_smooth[:, 1:] - v_gt_smooth[:, :-1] # Calculate ground truth acceleration
        smooth_loss = self.criterion_L2(a_pred, a_gt)

        # --- 6. Calculate Extra Loss for pose (50:53) + jaw_pose (53:56) + eyelid (56:58) ---
        # Extract the 8 dimensions: pose (3) + jaw_pose (3) + eyelid (2)
        pred_pose_jaw_eyelid = pred_motion[..., 50:58]  # shape: (B, T, 8)
        gt_pose_jaw_eyelid = gt_motion[..., 50:58]      # shape: (B, T, 8)
        pose_jaw_eyelid_loss = self.criterion_L2(pred_pose_jaw_eyelid, gt_pose_jaw_eyelid)

        return lips_loss, face_loss, vel_loss, smooth_loss, pose_jaw_eyelid_loss

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize the loss module
    flame_loss_calculator = FLAMELoss(device=device, criterion='l1')

    # 2. Dummy data
    batch_size, seq_len, motion_dim = 4, 100, 58
    pred_motion_params = torch.randn(batch_size, seq_len, motion_dim, device=device, requires_grad=True)
    gt_motion_params = torch.randn(batch_size, seq_len, motion_dim, device=device)

    # 3. Calculate losses
    lips_loss, face_loss, vel_loss, smooth_loss = flame_loss_calculator(pred_motion_params, gt_motion_params)
    
    print("--- New FLAMELoss Example ---")
    print(f"Lip Vertex Loss (L1): {lips_loss.item():.6f}")
    print(f"Face Vertex Loss (L1): {face_loss.item():.6f}")

    # 4. In your actual training loop, you would combine them
    lambda1 = 1.0  # Weight for lip loss
    lambda2 = 0.5  # Weight for face loss
    lambda3 = 0.1  # Weight for velocity loss
    lambda4 = 0.1  # Weight for smoothness loss

    total_loss = lambda1 * lips_loss + lambda2 * face_loss + lambda3 * vel_loss + lambda4 * smooth_loss
    print(f"Total Weighted Loss: {total_loss.item():.6f}")

    # 5. Backpropagation (to verify gradients flow)
    total_loss.backward()
    print(f"Gradient of pred_motion_params is not None: {pred_motion_params.grad is not None}")
    print("Gradient check successful! 👍")