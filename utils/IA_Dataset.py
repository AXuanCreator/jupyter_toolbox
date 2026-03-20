import os
import glob
import json
import shutil
import numpy as np

import cv2
import smplx
import torch
import torch.nn as nn
import torch.nn.functional as F
import romp
import argparse
from tqdm import tqdm
from pytorch3d.renderer import (
	PerspectiveCameras,
	MeshRenderer,
	MeshRasterizer,
	RasterizationSettings,
	BlendParams,
	SoftSilhouetteShader,
)
from pytorch3d.structures import Meshes
from segment_anything import SamPredictor, sam_model_registry

# GLOBAL 
CHECKPOINT = os.path.expanduser("~/third_party/segment-anything/ckpts/sam_vit_h_4b8939.pth")
MODEL = "vit_h"

HEATMAP_THRES = 0.30
PAF_THRES = 0.05
PAF_RATIO_THRES = 0.95
NUM_SAMPLE = 10
MIN_POSE_JOINT_COUNT = 4
MIN_POSE_LIMB_SCORE = 0.4
NUM_JOINTS = 25
BODY25_POSE_INDEX = [
	(0, 1),
	(14, 15),
	(22, 23),
	(16, 17),
	(18, 19),
	(24, 25),
	(26, 27),
	(6, 7),
	(2, 3),
	(4, 5),
	(8, 9),
	(10, 11),
	(12, 13),
	(30, 31),
	(32, 33),
	(36, 37),
	(34, 35),
	(38, 39),
	(20, 21),
	(28, 29),
	(40, 41),
	(42, 43),
	(44, 45),
	(46, 47),
	(48, 49),
	(50, 51),
]
BODY25_PART_PAIRS = [
	(1, 8),
	(1, 2),
	(1, 5),
	(2, 3),
	(3, 4),
	(5, 6),
	(6, 7),
	(8, 9),
	(9, 10),
	(10, 11),
	(8, 12),
	(12, 13),
	(13, 14),
	(1, 0),
	(0, 15),
	(15, 17),
	(0, 16),
	(16, 18),
	(2, 17),
	(5, 18),
	(14, 19),
	(19, 20),
	(14, 21),
	(11, 22),
	(22, 23),
	(11, 24),
]

joints_name = [
	"Nose",  # 0  => 24 (SMPL)
	"Neck",  # 1  => 12
	"RShoulder",  # 2  => 17
	"RElbow",  # 3  => 19
	"RWrist",  # 4  => 21
	"LShoulder",  # 5  => 16
	"LElbow",  # 6  => 18
	"LWrist",  # 7  => 20
	"MidHip",  # 8  => 0
	"RHip",  # 9  => 2
	"RKnee",  # 10 => 5
	"RAnkle",  # 11 => 8
	"LHip",  # 12 => 1
	"LKnee",  # 13 => 4
	"LAnkle",  # 14 => 7
	"REye",  # 15 => 25
	"LEye",  # 16 => 26
	"REar",  # 17 => 27
	"LEar",  # 18 => 28
	"LBigToe",  # 19 => 29
	"LSmallToe",  # 20 => 30
	"LHeel",  # 21 => 31
	"RBigToe",  # 22 => 32
	"RSmallToe",  # 23 => 33
	"RHeel",  # 24 => 34
]

SELECT_JOINTS = [
	0,
	1,
	2,
	3,
	4,
	5,
	6,
	7,
	9,
	10,
	11,
	12,
	13,
	14,
	15,
	16,
	17,
	18,
	19,
	20,
	21,
	22,
	23,
	24,
]

DEVICE = "cuda"


class BODY25JointMapper:
	SMPL_TO_BODY25 = [
		24,
		12,
		17,
		19,
		21,
		16,
		18,
		20,
		0,
		2,
		5,
		8,
		1,
		4,
		7,
		25,
		26,
		27,
		28,
		29,
		30,
		31,
		32,
		33,
		34,
	]

	def __init__(self):
		self.mapping = self.SMPL_TO_BODY25

	def __call__(self, smpl_output, *args, **kwargs):
		return smpl_output.joints[:, self.mapping]


def _optimize(optimizer, closure, max_iter=10):
	pbar = tqdm(range(max_iter))
	for i in pbar:
		loss = optimizer.step(closure)
		pbar.set_postfix_str(f"loss: {loss.detach().cpu().numpy():.6f}")


def _project(projection_matrices, keypoints_3d):
	p = (
		torch.einsum("ij,mnj->mni", projection_matrices[:3, :3], keypoints_3d)
		+ projection_matrices[:3, 3]
	)
	p = p[..., :2] / p[..., 2:3]
	return p


def _build_renderer(camera, IMG_SIZE):
	K = camera["intrinsic"]
	K = torch.from_numpy(K).float().to(DEVICE)

	R = torch.eye(3, device=DEVICE)[None]
	R[:, 0] *= -1
	R[:, 1] *= -1
	t = torch.zeros(1, 3, device=DEVICE)

	cameras = PerspectiveCameras(
		focal_length=K[None, [0, 1], [0, 1]],
		principal_point=K[None, [0, 1], [2, 2]],
		R=R,
		T=t,
		image_size=[IMG_SIZE],
		in_ndc=False,
		device=DEVICE,
	)
	blend_params = BlendParams(sigma=1e-4, gamma=1e-4)

	raster_settings = RasterizationSettings(
		image_size=IMG_SIZE,
		blur_radius=np.log(1.0 / 1e-4 - 1.0) * blend_params.sigma,
		faces_per_pixel=100,
	)

	renderer = MeshRenderer(
		rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
		shader=SoftSilhouetteShader(blend_params=blend_params),
	)
	return renderer


@torch.no_grad()
def generate_poses_optimized(data_dir, gender, keypoints_threshold, use_silhouette, downscale=1.0):
	camera = dict(np.load(os.path.join(data_dir, "cameras.npz")))
	if downscale > 1:
		camera["intrinsic"][:2] /= downscale
	projection_matrices = camera["intrinsic"] @ camera["extrinsic"][:3]
	projection_matrices = torch.from_numpy(projection_matrices).float().to(DEVICE)

	# prepare data
	joint_mapper = BODY25JointMapper()
	smpl_params = dict(np.load(f"{data_dir}/poses.npz"))
	keypoints_2d = np.load(f"{data_dir}/keypoints.npy")
	keypoints_2d = torch.from_numpy(keypoints_2d).float().to(DEVICE)

	params = {}
	for k, v in smpl_params.items():
		if k == "thetas":
			tensor = torch.from_numpy(v[:, :3]).clone().to(DEVICE)
			params["global_orient"] = nn.Parameter(tensor)
			tensor = torch.from_numpy(v[:, 3:]).clone().to(DEVICE)
			params["body_pose"] = nn.Parameter(tensor)
		elif k == "betas":
			tensor = torch.from_numpy(v).clone().to(DEVICE)
			params[k] = nn.Parameter(tensor[None])
		# params[k] = tensor[None]
		else:
			tensor = torch.from_numpy(v).clone().to(DEVICE)
			params[k] = nn.Parameter(tensor)

	body_model = smplx.SMPL("./lib/model/SMPLX/smpl", gender=gender)
	body_model.to(DEVICE)

	# optimize with keypoints
	optimizer = torch.optim.Adam(params.values(), lr=1e-3)

	def closure():
		optimizer.zero_grad()
		smpl_output = body_model(**params)
		keypoints_pred = _project(projection_matrices, joint_mapper(smpl_output))

		error = (keypoints_2d[..., :2] - keypoints_pred).square().sum(-1).sqrt()

		m1 = keypoints_2d[..., 2] > keypoints_threshold
		mask = m1
		error = error * mask.float()

		loss = error[:, SELECT_JOINTS]
		loss = loss.mean()

		reg = (
			(smpl_output.vertices[1:] - smpl_output.vertices[:-1])
			.square()
			.sum(-1)
			.sqrt()
		)
		loss += reg.mean()

		loss.backward()
		return loss

	_optimize(optimizer, closure, max_iter=200)

	if use_silhouette:
		masks = sorted(glob.glob(f"{data_dir}/masks/*"))
		masks = [cv2.imread(p)[..., 0] for p in masks]
		if downscale > 1:
			masks = [
				cv2.resize(m, dsize=None, fx=1 / downscale, fy=1 / downscale)
				for m in masks
			]
		masks = np.stack(masks, axis=0)

		img_size = masks[0].shape[:2]
		renderer = _build_renderer(camera, img_size)

		for i in range(len(masks)):
			mask = torch.from_numpy(masks[i: i + 1]).float().to(DEVICE) / 255

			optimizer = torch.optim.LBFGS(
				params.values(), line_search_fn="strong_wolfe"
			)

			def closure():
				optimizer.zero_grad()

				# silhouette loss
				smpl_output = body_model(
					betas=params["betas"].clone().detach(),
					global_orient=params["global_orient"][i: i + 1],
					body_pose=params["body_pose"][i: i + 1],
					transl=params["transl"][i: i + 1],
				)

				# keypoints loss
				keypoints_pred = _project(
					projection_matrices, joint_mapper(smpl_output)
				)
				loss_keypoints = (
					(keypoints_2d[i: i + 1, :, :2] - keypoints_pred)
					.square()
					.sum(-1)
					.sqrt()
				)

				m1 = keypoints_2d[i: i + 1, :, 2] > 0
				loss_keypoints = (loss_keypoints * m1.float()).mean()

				meshes = Meshes(
					verts=smpl_output.vertices,
					faces=body_model.faces_tensor[None].repeat(1, 1, 1),
				)
				silhouette = renderer(meshes)[..., 3]
				loss_silhouette = F.mse_loss(mask, silhouette)

				loss = loss_silhouette  # + loss_keypoints
				loss.backward()
				return loss

			_optimize(optimizer, closure, max_iter=10)

	smpl_params = dict(smpl_params)
	for k in smpl_params:
		if k == "betas":
			smpl_params[k] = params[k][0].detach().cpu().numpy()
		elif k == "thetas":
			smpl_params[k][:, :3] = params["global_orient"].detach().cpu().numpy()
			smpl_params[k][:, 3:] = params["body_pose"].detach().cpu().numpy()
		elif k == "body_pose":
			smpl_params[k] = params[k].detach().cpu().numpy()
			smpl_params[k][:, -12:] = 0
		else:
			smpl_params[k] = params[k].detach().cpu().numpy()
	np.savez(f"{data_dir}/poses_optimized.npz", **smpl_params)


def generate_poses_cameras(data_dir, fov=60):
	"""生成pose.npz和cameras.npz文件

	Args:
			image_dir (str): 数据集图片路径
			data_dir (str): 数据集根路径
	"""
	settings = romp.main.default_settings
	romp_model = romp.ROMP(settings)

	results = []
	for p in tqdm(sorted(glob.glob(f"{data_dir}/images/*"))):
		img = cv2.imread(p)
		result = romp_model(img)
		if result["body_pose"].shape[0] > 1:
			result = {k: v[0:1] for k, v in result.items()}
		results.append(result)

	results = {k: np.concatenate([r[k] for r in results], axis=0) for k in result}

	np.savez(
		f"{data_dir}/poses.npz",
		**{
			"betas": results["smpl_betas"].mean(axis=0),
			"global_orient": results["smpl_thetas"][:, :3],
			"body_pose": results["smpl_thetas"][:, 3:],
			"transl": results["cam_trans"],
		},
	)

	# ROMP assumes FOV=60
	f = max(img.shape[:2]) / 2 * 1 / np.tan(np.radians(fov / 2))
	K = np.eye(3)
	K[0, 0] = K[1, 1] = f
	K[0, 2] = img.shape[1] / 2
	K[1, 2] = img.shape[0] / 2
	np.savez(
		f"{data_dir}/cameras.npz",
		**{
			"intrinsic": K,
			"extrinsic": np.eye(4),
			"height": img.shape[0],
			"width": img.shape[1],
		},
	)


def generate_keypoints_npy(data_dir):
	# Initialize an empty list to accumulate the pose data
	pose_data_list = []

	# Loop over all JSON files in the folder
	json_dir = os.path.join(data_dir, 'keypoints_json')
	for JSON_FILE in tqdm(sorted(os.listdir(json_dir))):
		# Check if the file is a JSON file
		if JSON_FILE.endswith(".json"):
			# Construct the full path to the JSON file
			JSON_PATH = os.path.join(json_dir, JSON_FILE)

			# Load the JSON data
			with open(JSON_PATH, "r") as f:
				data = json.load(f)

			# Extract the pose data from the JSON data
			pose_data = np.array(data["people"][0]["pose_keypoints_2d"]).reshape(
				(-1, 3)
			)

			# Add the pose data to the list
			pose_data_list.append(pose_data)

	# Convert the list of pose data arrays to a single NumPy array
	pose_data_array = np.stack(pose_data_list, axis=0)

	# Save the pose data as an NPY file
	save_path = os.path.join(data_dir, "keypoints")
	np.save(save_path, pose_data_array)


def generate_mask(root):
	sam = sam_model_registry[MODEL](checkpoint=CHECKPOINT)
	sam.to("cuda")
	predictor = SamPredictor(sam)

	img_lists = sorted(glob.glob(f"{root}/images/*.png"))
	keypoints = np.load(f"{root}/keypoints.npy")
	os.makedirs(f"{root}/masks_sam", exist_ok=True)
	os.makedirs(f"{root}/masks_sam_images", exist_ok=True)
	for fn, pts in tqdm(zip(img_lists, keypoints), total=len(img_lists)):
		img = cv2.imread(fn)
		predictor.set_image(img)
		m = pts[..., -1] > 0.5
		pts = pts[m]
		masks, _, _ = predictor.predict(pts[:, :2], np.ones_like(pts[:, 0]))
		mask = masks.sum(axis=0) > 0
		cv2.imwrite(fn.replace("images", "masks_sam"), mask * 255)

		img[~mask] = 0
		cv2.imwrite(fn.replace("images", "masked_sam_images"), img)

	os.makedirs(os.path.join(root, "masks"), exist_ok=True)
	os.makedirs(os.path.join(root, "masked_images"), exist_ok=True)

	for fn in tqdm(glob.glob(f"{root}/masks_sam/*.png")):
		img = cv2.imread(fn, cv2.IMREAD_GRAYSCALE)

		_, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY)
		# _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

		kernel = np.ones((5, 5), np.uint8)
		thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)  #
		thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

		num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
		largest_component_index = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
		largest_component_mask = (labels == largest_component_index).astype(np.uint8) * 255

		cv2.imwrite(fn.replace("masks_sam", "masks"), largest_component_mask)

		mask = largest_component_mask > 0
		img = cv2.imread(fn.replace("masks_sam", "images"))
		img[~mask] = 0
		cv2.imwrite(fn.replace("masks_sam", "masked_images"), img)


def generate_dataset(data_root, flag, layer1, layer2, gender='neutral', keypoints_threshold=0.2, silhouette=False, downscale=1.0, delete_mask_dir=True):
	"""Main"""
	for l1 in layer1:
		for l2 in layer2:
			data_path = f'{data_root}/{l1}/{l2}'
			if flag[0] == 'y':
				print('1.generate keypoints.npy')
				generate_keypoints_npy(data_path)
			if flag[1] == 'y':
				print('2.generate mask')
				generate_mask(data_path)
			if flag[2] == "y":
				print('3.generate cameras.npz')
				generate_poses_cameras(data_path, fov=60)
			if flag[3] == "y":
				print('4.generate poses_optimized.npz')
				generate_poses_optimized(
					data_path,
					gender,
					keypoints_threshold,
					silhouette,
					downscale,
				)

			if delete_mask_dir:
				if os.path.exists(os.path.join(data_path, 'masks_sam')):
					shutil.rmtree(os.path.join(data_path, 'masks_sam'))
				if os.path.exists(os.path.join(data_path, 'masks_sam_images')):
					shutil.rmtree(os.path.join(data_path, 'masks_sam_images'))
				if os.path.exists(os.path.join(data_path, 'masked_images')):
					shutil.rmtree(os.path.join(data_path, 'masked_images'))
				print('unnecessary folders delete complete')

			print('generate finish')


if __name__ == "__main__":
	generate_dataset('./', 'yyyy', ['magicman'], ['0'])
