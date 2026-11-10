import os
import torch
import numpy as np
import torch.nn.functional as F

def save_tensor_as_video(render_image, out_dir, i):
    os.makedirs(out_dir, exist_ok=True)
    
    video_name = f"{i:03d}.mp4"
    video_path = os.path.join(out_dir, video_name)

    first_half = render_image[:render_image.shape[0]//2]
    second_half = render_image[render_image.shape[0]//2:]

    concatenated = torch.cat([first_half, second_half], dim=3)
    
    frames = concatenated.detach().cpu().numpy()
    frames = frames.transpose(0, 2, 3, 1)        
    
    if frames.max() <= 1.0:
        frames = (frames * 255).astype('uint8')
    else:
        frames = frames.astype('uint8')
    num_frames, height, width, _ = frames.shape
    fps = 25 

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    for frame in frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)
    
    video_writer.release()
    print(f": {video_path}")

def load_templates():
    templates_path = "assets/FLAME/expression_templates_famos"
    classes_to_load = ["lips_back", "rolling_lips", "mouth_side", "kissing", "high_smile", "mouth_up",
                       "mouth_middle", "mouth_down", "blow_cheeks", "cheeks_in", "jaw", "lips_up"]
    templates = {}
    for subject in os.listdir(templates_path):
        if os.path.isdir(os.path.join(templates_path, subject)):
            for template in os.listdir(os.path.join(templates_path, subject)):
                if template.endswith(".mp4"):
                    continue
                if template not in classes_to_load:
                    continue
                exps = []
                for npy_file in os.listdir(os.path.join(templates_path, subject, template)):
                    params = np.load(os.path.join(templates_path, subject, template, npy_file), allow_pickle=True)
                    exp = params.item()['expression'].squeeze()
                    exps.append(exp)
                templates[subject+template] = np.array(exps)
    print('Number of expression templates loaded: ', len(templates.keys()))
    
    return templates



def tensor_to_image(image_tensor):
    """Converts a tensor to a numpy image."""
    image = image_tensor.permute(1,2,0).cpu().numpy()*255.0
    image = np.clip(image, 0, 255)
    image = image.astype(np.uint8)
    return image

def image_to_tensor(image):
    """Converts a numpy image to a tensor."""
    image = torch.from_numpy(image).permute(2,0,1).float()/255.0
    return image


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_module(module, module_name=None):
    
    for param in module.parameters():
        param.requires_grad_(False)

    module.eval()


def unfreeze_module(module, module_name=None):
    
    for param in module.parameters():
        param.requires_grad_(True)

    module.train()

import cv2
from torchvision.utils import make_grid


def batch_draw_keypoints(images, landmarks, color=(255, 255, 255), radius=1):
    if isinstance(landmarks, torch.Tensor):
        landmarks = landmarks.cpu().numpy()
        landmarks = landmarks.copy()*112 + 112

    if isinstance(images, torch.Tensor):
        images = images.cpu().numpy().transpose(0, 2, 3, 1)
        images = (images * 255).astype('uint8')
        images = np.ascontiguousarray(images[..., ::-1])

    plotted_images = []
    for image, landmark in zip(images, landmarks):
        for point in landmark:
            image = cv2.circle(image, (int(point[0]), int(point[1])), radius, color, -1)
        plotted_images.append(image)

    return plotted_images

def make_grid_from_opencv_images(images, nrow=12):
    """ Create a grid of images from the list of cv2 images in images"""
    images = np.array(images)
    images = images[..., ::-1]
    images = np.array(images)
    images = torch.from_numpy(images).permute(0, 3, 1, 2).float()/255.
    grid = make_grid(images, nrow=nrow)
    return grid


# borrowed from https://github.com/daniilidis-group/neural_renderer/blob/master/neural_renderer/vertices_to_faces.py
def face_vertices(vertices, faces):
    """ 
    :param vertices: [batch size, number of vertices, 3]
    :param faces: [batch size, number of faces, 3]
    :return: [batch size, number of faces, 3, 3]
    """
    assert (vertices.ndimension() == 3)
    assert (faces.ndimension() == 3)
    assert (vertices.shape[0] == faces.shape[0])
    assert (vertices.shape[2] == 3)
    assert (faces.shape[2] == 3)

    bs, nv = vertices.shape[:2]
    bs, nf = faces.shape[:2]
    device = vertices.device
    faces = faces + (torch.arange(bs, dtype=torch.int32).to(device) * nv)[:, None, None]
    vertices = vertices.reshape((bs * nv, 3))
    # pytorch only supports long and byte tensors for indexing
    return vertices[faces.long()]
    
def vertex_normals(vertices, faces):
    """
    :param vertices: [batch size, number of vertices, 3]
    :param faces: [batch size, number of faces, 3]
    :return: [batch size, number of vertices, 3]
    """
    assert (vertices.ndimension() == 3)
    assert (faces.ndimension() == 3)
    assert (vertices.shape[0] == faces.shape[0])
    assert (vertices.shape[2] == 3)
    assert (faces.shape[2] == 3)
    bs, nv = vertices.shape[:2]
    bs, nf = faces.shape[:2]
    device = vertices.device
    normals = torch.zeros(bs * nv, 3).to(device)

    faces = faces + (torch.arange(bs, dtype=torch.int32).to(device) * nv)[:, None, None] # expanded faces
    vertices_faces = vertices.reshape((bs * nv, 3))[faces.long()]

    faces = faces.reshape(-1, 3)
    vertices_faces = vertices_faces.reshape(-1, 3, 3)

    # normals.index_add_(0, faces[:, 1].long(), 
    #                    torch.cross(vertices_faces[:, 2] - vertices_faces[:, 1], vertices_faces[:, 0] - vertices_faces[:, 1]))
    # normals.index_add_(0, faces[:, 2].long(), 
    #                    torch.cross(vertices_faces[:, 0] - vertices_faces[:, 2], vertices_faces[:, 1] - vertices_faces[:, 2]))
    # normals.index_add_(0, faces[:, 0].long(),
    #                    torch.cross(vertices_faces[:, 1] - vertices_faces[:, 0], vertices_faces[:, 2] - vertices_faces[:, 0]))

    normals.index_add_(0, faces[:, 1].long(), 
                   torch.cross(vertices_faces[:, 2] - vertices_faces[:, 1], 
                               vertices_faces[:, 0] - vertices_faces[:, 1], 
                               dim=-1))
    normals.index_add_(0, faces[:, 2].long(), 
                    torch.cross(vertices_faces[:, 0] - vertices_faces[:, 2], 
                                vertices_faces[:, 1] - vertices_faces[:, 2], 
                                dim=-1))
    normals.index_add_(0, faces[:, 0].long(),
                    torch.cross(vertices_faces[:, 1] - vertices_faces[:, 0], 
                                vertices_faces[:, 2] - vertices_faces[:, 0], 
                                dim=-1))

    normals = F.normalize(normals, eps=1e-6, dim=1)
    normals = normals.reshape((bs, nv, 3))
    # pytorch only supports long and byte tensors for indexing
    return normals

def batch_orth_proj(X, camera):
    ''' orthgraphic projection
        X:  3d vertices, [bz, n_point, 3]
        camera: scale and translation, [bz, 3], [scale, tx, ty]
    '''
    #print('--------')
    #print(camera[0, 1:].abs())
    #print(X[0].abs().mean(0))

    camera = camera.clone().view(-1, 1, 3)
    X_trans = X[:, :, :2] + camera[:, :, 1:]
    #print(X_trans[0].abs().mean(0))
    X_trans = torch.cat([X_trans, X[:,:,2:]], 2)
    Xn = (camera[:, :, 0:1] * X_trans)
    return Xn