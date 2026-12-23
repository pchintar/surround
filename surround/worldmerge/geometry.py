"""Calibrated ERP extraction, projection, and backprojection (OpenCV axes)."""
import numpy as np

FACES = ((0, 0), (90, 0), (180, 0), (-90, 0), (0, 90), (0, -90))


def face_rotation(yaw, pitch):
    y, p = np.deg2rad([yaw, pitch])
    f = np.array([np.sin(y)*np.cos(p), -np.sin(p), np.cos(y)*np.cos(p)])
    r = np.array([np.cos(y), 0., -np.sin(y)])
    return np.stack((r, np.cross(f, r), f), axis=1)


def cube_intrinsics(size, fov=90):
    f = size / (2 * np.tan(np.deg2rad(fov)/2))
    return np.array([[f, 0, (size-1)/2], [0, f, (size-1)/2], [0, 0, 1]], np.float32)


def perspective(erp, rotation, size=392, fov=90):
    """Bilinear sampling, periodic longitude and clamped latitude."""
    h, w = erp.shape[:2]
    k = cube_intrinsics(size, fov)
    yy, xx = np.indices((size, size))
    rays = np.stack(((xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1], np.ones_like(xx)), -1)
    rays = rays @ rotation.T
    yaw = np.arctan2(rays[...,0], rays[...,2])
    pitch = np.arctan2(-rays[...,1], np.hypot(rays[...,0], rays[...,2]))
    x = (yaw/(2*np.pi)+.5)*w-.5
    y = np.clip((.5-pitch/np.pi)*h-.5, 0, h-1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = (x-x0)[...,None], (y-y0)[...,None]
    x1, y1 = (x0+1)%w, np.minimum(y0+1,h-1)
    x0 %= w
    rgb = (1-b)*((1-a)*erp[y0,x0]+a*erp[y0,x1])+b*((1-a)*erp[y1,x0]+a*erp[y1,x1])
    return np.clip(np.rint(rgb),0,255).astype(np.uint8), k


def face_pose(pose, rotation):
    local = np.eye(4)
    local[:3,:3] = rotation
    return pose @ local


def backproject(x, y, depth, k, pose):
    pix = np.stack((x, y, np.ones_like(x)), -1)
    cam = (pix @ np.linalg.inv(k).T) * depth[...,None]
    return cam @ pose[:3,:3].T + pose[:3,3]


def project(points, k, pose):
    cam = (points - pose[:3,3]) @ pose[:3,:3]
    z = cam[:,2]
    q = cam @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = q[:,:2] / q[:,2,None]
    return uv, z
