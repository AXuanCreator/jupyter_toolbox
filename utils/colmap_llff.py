#!/user/bin/env python3
# -*- coding: utf-8 -*-

import os
import logging
from argparse import ArgumentParser
import shutil
import numpy as np
import sys
import sqlite3
import subprocess
import collections
import struct

CameraModel = collections.namedtuple(
	"CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple(
	"Camera", ["id", "model", "width", "height", "params"])
BaseImage = collections.namedtuple(
	"Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = collections.namedtuple(
	"Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])


class Image(BaseImage):
	def qvec2rotmat(self):
		return qvec2rotmat(self.qvec)


CAMERA_MODELS = {
	CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
	CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
	CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
	CameraModel(model_id=3, model_name="RADIAL", num_params=5),
	CameraModel(model_id=4, model_name="OPENCV", num_params=8),
	CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
	CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),
	CameraModel(model_id=7, model_name="FOV", num_params=5),
	CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),
	CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),
	CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12)
}
CAMERA_MODEL_IDS = dict([(camera_model.model_id, camera_model) \
                         for camera_model in CAMERA_MODELS])


def array_to_blob(array):
	if IS_PYTHON3:
		return array.tobytes()
	else:
		return np.getbuffer(array)


def blob_to_array(blob, dtype, shape=(-1,)):
	if IS_PYTHON3:
		return np.frombuffer(blob, dtype=dtype).reshape(*shape)
	else:
		return np.frombuffer(blob, dtype=dtype).reshape(*shape)


class COLMAPDatabase(sqlite3.Connection):

	@staticmethod
	def connect(database_path):
		return sqlite3.connect(database_path, factory=COLMAPDatabase)

	def __init__(self, *args, **kwargs):
		super(COLMAPDatabase, self).__init__(*args, **kwargs)

		self.create_tables = lambda: self.executescript(CREATE_ALL)
		self.create_cameras_table = \
			lambda: self.executescript(CREATE_CAMERAS_TABLE)
		self.create_descriptors_table = \
			lambda: self.executescript(CREATE_DESCRIPTORS_TABLE)
		self.create_images_table = \
			lambda: self.executescript(CREATE_IMAGES_TABLE)
		self.create_two_view_geometries_table = \
			lambda: self.executescript(CREATE_TWO_VIEW_GEOMETRIES_TABLE)
		self.create_keypoints_table = \
			lambda: self.executescript(CREATE_KEYPOINTS_TABLE)
		self.create_matches_table = \
			lambda: self.executescript(CREATE_MATCHES_TABLE)
		self.create_name_index = lambda: self.executescript(CREATE_NAME_INDEX)

	def update_camera(self, model, width, height, params, camera_id):
		params = np.asarray(params, np.float64)
		cursor = self.execute(
			"UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
			(model, width, height, array_to_blob(params), camera_id))
		return cursor.lastrowid


def round_python3(number):
	rounded = round(number)
	if abs(number - rounded) == 0.5:
		return 2.0 * round(number / 2.0)
	return rounded


def minify(basedir, factors=[], resolutions=[]):
	needtoload = False
	for r in factors:
		imgdir = os.path.join(basedir, 'images_{}'.format(r))
		if not os.path.exists(imgdir):
			needtoload = True
	for r in resolutions:
		imgdir = os.path.join(basedir, 'images_{}x{}'.format(r[1], r[0]))
		if not os.path.exists(imgdir):
			needtoload = True
	if not needtoload:
		return

	from shutil import copy
	from subprocess import check_output

	imgdir = os.path.join(basedir, 'images')
	imgs = [os.path.join(imgdir, f) for f in sorted(os.listdir(imgdir))]
	imgs = [f for f in imgs if any([f.endswith(ex) for ex in ['JPG', 'jpg', 'png', 'jpeg', 'PNG']])]
	imgdir_orig = imgdir

	wd = os.getcwd()

	for r in factors + resolutions:
		if isinstance(r, int):
			name = 'images_{}'.format(r)
			resizearg = '{}%'.format(int(100. / r))
		else:
			name = 'images_{}x{}'.format(r[1], r[0])
			resizearg = '{}x{}'.format(r[1], r[0])
		imgdir = os.path.join(basedir, name)
		if os.path.exists(imgdir):
			continue

		print('Minifying', r, basedir)

		os.makedirs(imgdir)
		check_output('cp {}/* {}'.format(imgdir_orig, imgdir), shell=True)

		ext = imgs[0].split('.')[-1]
		args = ' '.join(['mogrify', '-resize', resizearg, '-format', 'png', '*.{}'.format(ext)])
		print(args)
		os.chdir(imgdir)
		check_output(args, shell=True)
		os.chdir(wd)

		if ext != 'png':
			check_output('rm {}/*.{}'.format(imgdir, ext), shell=True)
			print('Removed duplicates')
		print('Done')


def save_poses(basedir, poses, pts3d, perm):
	pts_arr = []
	vis_arr = []
	for k in pts3d:
		pts_arr.append(pts3d[k].xyz)
		cams = [0] * poses.shape[-1]
		for ind in pts3d[k].image_ids:
			if len(cams) < ind - 1:
				print('ERROR: the correct camera poses for current points cannot be accessed')
				return
			cams[ind - 1] = 1
		vis_arr.append(cams)

	pts_arr = np.array(pts_arr)
	vis_arr = np.array(vis_arr)
	print('Points', pts_arr.shape, 'Visibility', vis_arr.shape)

	zvals = np.sum(-(pts_arr[:, np.newaxis, :].transpose([2, 0, 1]) - poses[:3, 3:4, :]) * poses[:3, 2:3, :], 0)
	valid_z = zvals[vis_arr == 1]
	print('Depth stats', valid_z.min(), valid_z.max(), valid_z.mean())

	save_arr = []
	for i in perm:
		vis = vis_arr[:, i]
		zs = zvals[:, i]
		zs = zs[vis == 1]
		close_depth, inf_depth = np.percentile(zs, .1), np.percentile(zs, 99.9)
		# print( i, close_depth, inf_depth )

		save_arr.append(np.concatenate([poses[..., i].ravel(), np.array([close_depth, inf_depth])], 0))
	save_arr = np.array(save_arr)

	np.save(os.path.join(basedir, 'poses_bounds.npy'), save_arr)


def load_colmap_data(realdir):
	camerasfile = os.path.join(realdir, 'sparse/0/cameras.bin')
	camdata = read_cameras_binary(camerasfile)

	# cam = camdata[camdata.keys()[0]]
	list_of_keys = list(camdata.keys())
	cam = camdata[list_of_keys[0]]
	print('Cameras', len(cam))

	h, w, f = cam.height, cam.width, cam.params[0]
	# w, h, f = factor * w, factor * h, factor * f
	hwf = np.array([h, w, f]).reshape([3, 1])

	imagesfile = os.path.join(realdir, 'sparse/0/images.bin')
	imdata = read_images_binary(imagesfile)

	w2c_mats = []
	bottom = np.array([0, 0, 0, 1.]).reshape([1, 4])

	names = [imdata[k].name for k in imdata]
	print('Images #', len(names))
	perm = np.argsort(names)
	for k in imdata:
		im = imdata[k]
		R = im.qvec2rotmat()
		t = im.tvec.reshape([3, 1])
		m = np.concatenate([np.concatenate([R, t], 1), bottom], 0)
		w2c_mats.append(m)

	w2c_mats = np.stack(w2c_mats, 0)
	c2w_mats = np.linalg.inv(w2c_mats)

	poses = c2w_mats[:, :3, :4].transpose([1, 2, 0])
	poses = np.concatenate([poses, np.tile(hwf[..., np.newaxis], [1, 1, poses.shape[-1]])], 1)

	points3dfile = os.path.join(realdir, 'sparse/0/points3D.bin')
	pts3d = read_points3d_binary(points3dfile)

	# must switch to [-u, r, -t] from [r, -u, t], NOT [r, u, -t]
	poses = np.concatenate([poses[:, 1:2, :], poses[:, 0:1, :], -poses[:, 2:3, :], poses[:, 3:4, :],
	                        poses[:, 4:5, :]], 1)

	return poses, pts3d, perm


def run_colmap(basedir, match_type):
	# logfile_name = os.path.join(basedir, 'colmap_output.txt')
	# logfile = open(logfile_name, 'w')

	# 特征提取
	os.system(f'colmap feature_extractor '
	          f'--database_path {os.path.join(basedir, "database.db")} '
	          f'--image_path {os.path.join(basedir, "images")} '
	          f'--ImageReader.single_camera 1')
	print('Features extracted')

	# 特征匹配
	os.system(f'colmap {match_type} '
	          f'--database_path {os.path.join(basedir, "database.db")}')
	print('Features matched')

	p = os.path.join(basedir, 'sparse')
	if not os.path.exists(p):
		os.makedirs(p)

	# 稀疏重建
	os.system(f'colmap mapper '
	          f'--database_path {os.path.join(basedir, "database.db")} '
	          f'--image_path {os.path.join(basedir, "images")} '
	          f'--output_path {os.path.join(basedir, "sparse")} '
	          f'--Mapper.num_threads 16 '
	          f'--Mapper.init_min_tri_angle 4 '
	          f'--Mapper.multiple_models 0 '
	          f'--Mapper.extract_colors 0')
	print('Sparse map created')


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
	"""Read and unpack the next bytes from a binary file.
	:param fid:
	:param num_bytes: Sum of combination of {2, 4, 8}, e.g. 2, 6, 16, 30, etc.
	:param format_char_sequence: List of {c, e, f, d, h, H, i, I, l, L, q, Q}.
	:param endian_character: Any of {@, =, <, >, !}
	:return: Tuple of read and unpacked values.
	"""
	data = fid.read(num_bytes)
	return struct.unpack(endian_character + format_char_sequence, data)


def read_cameras_text(path):
	"""
	see: src/base/reconstruction.cc
		void Reconstruction::WriteCamerasText(const std::string& path)
		void Reconstruction::ReadCamerasText(const std::string& path)
	"""
	cameras = {}
	with open(path, "r") as fid:
		while True:
			line = fid.readline()
			if not line:
				break
			line = line.strip()
			if len(line) > 0 and line[0] != "#":
				elems = line.split()
				camera_id = int(elems[0])
				model = elems[1]
				width = int(elems[2])
				height = int(elems[3])
				params = np.array(tuple(map(float, elems[4:])))
				cameras[camera_id] = Camera(id=camera_id, model=model,
				                            width=width, height=height,
				                            params=params)
	return cameras


def read_cameras_binary(path_to_model_file):
	"""
	see: src/base/reconstruction.cc
		void Reconstruction::WriteCamerasBinary(const std::string& path)
		void Reconstruction::ReadCamerasBinary(const std::string& path)
	"""
	cameras = {}
	with open(path_to_model_file, "rb") as fid:
		num_cameras = read_next_bytes(fid, 8, "Q")[0]
		for camera_line_index in range(num_cameras):
			camera_properties = read_next_bytes(
				fid, num_bytes=24, format_char_sequence="iiQQ")
			camera_id = camera_properties[0]
			model_id = camera_properties[1]
			model_name = CAMERA_MODEL_IDS[camera_properties[1]].model_name
			width = camera_properties[2]
			height = camera_properties[3]
			num_params = CAMERA_MODEL_IDS[model_id].num_params
			params = read_next_bytes(fid, num_bytes=8 * num_params,
			                         format_char_sequence="d" * num_params)
			cameras[camera_id] = Camera(id=camera_id,
			                            model=model_name,
			                            width=width,
			                            height=height,
			                            params=np.array(params))
		assert len(cameras) == num_cameras
	return cameras


def read_images_text(path):
	"""
	see: src/base/reconstruction.cc
		void Reconstruction::ReadImagesText(const std::string& path)
		void Reconstruction::WriteImagesText(const std::string& path)
	"""
	images = {}
	with open(path, "r") as fid:
		while True:
			line = fid.readline()
			if not line:
				break
			line = line.strip()
			if len(line) > 0 and line[0] != "#":
				elems = line.split()
				image_id = int(elems[0])
				qvec = np.array(tuple(map(float, elems[1:5])))
				tvec = np.array(tuple(map(float, elems[5:8])))
				camera_id = int(elems[8])
				image_name = elems[9]
				elems = fid.readline().split()
				xys = np.column_stack([tuple(map(float, elems[0::3])),
				                       tuple(map(float, elems[1::3]))])
				point3D_ids = np.array(tuple(map(int, elems[2::3])))
				images[image_id] = Image(
					id=image_id, qvec=qvec, tvec=tvec,
					camera_id=camera_id, name=image_name,
					xys=xys, point3D_ids=point3D_ids)
	return images


def read_images_binary(path_to_model_file):
	"""
	see: src/base/reconstruction.cc
		void Reconstruction::ReadImagesBinary(const std::string& path)
		void Reconstruction::WriteImagesBinary(const std::string& path)
	"""
	images = {}
	with open(path_to_model_file, "rb") as fid:
		num_reg_images = read_next_bytes(fid, 8, "Q")[0]
		for image_index in range(num_reg_images):
			binary_image_properties = read_next_bytes(
				fid, num_bytes=64, format_char_sequence="idddddddi")
			image_id = binary_image_properties[0]
			qvec = np.array(binary_image_properties[1:5])
			tvec = np.array(binary_image_properties[5:8])
			camera_id = binary_image_properties[8]
			image_name = ""
			current_char = read_next_bytes(fid, 1, "c")[0]
			while current_char != b"\x00":  # look for the ASCII 0 entry
				image_name += current_char.decode("utf-8")
				current_char = read_next_bytes(fid, 1, "c")[0]
			num_points2D = read_next_bytes(fid, num_bytes=8,
			                               format_char_sequence="Q")[0]
			x_y_id_s = read_next_bytes(fid, num_bytes=24 * num_points2D,
			                           format_char_sequence="ddq" * num_points2D)
			xys = np.column_stack([tuple(map(float, x_y_id_s[0::3])),
			                       tuple(map(float, x_y_id_s[1::3]))])
			point3D_ids = np.array(tuple(map(int, x_y_id_s[2::3])))
			images[image_id] = Image(
				id=image_id, qvec=qvec, tvec=tvec,
				camera_id=camera_id, name=image_name,
				xys=xys, point3D_ids=point3D_ids)
	return images


def read_points3D_text(path):
	"""
	see: src/base/reconstruction.cc
		void Reconstruction::ReadPoints3DText(const std::string& path)
		void Reconstruction::WritePoints3DText(const std::string& path)
	"""
	points3D = {}
	with open(path, "r") as fid:
		while True:
			line = fid.readline()
			if not line:
				break
			line = line.strip()
			if len(line) > 0 and line[0] != "#":
				elems = line.split()
				point3D_id = int(elems[0])
				xyz = np.array(tuple(map(float, elems[1:4])))
				rgb = np.array(tuple(map(int, elems[4:7])))
				error = float(elems[7])
				image_ids = np.array(tuple(map(int, elems[8::2])))
				point2D_idxs = np.array(tuple(map(int, elems[9::2])))
				points3D[point3D_id] = Point3D(id=point3D_id, xyz=xyz, rgb=rgb,
				                               error=error, image_ids=image_ids,
				                               point2D_idxs=point2D_idxs)
	return points3D


def read_points3d_binary(path_to_model_file):
	"""
	see: src/base/reconstruction.cc
		void Reconstruction::ReadPoints3DBinary(const std::string& path)
		void Reconstruction::WritePoints3DBinary(const std::string& path)
	"""
	points3D = {}
	with open(path_to_model_file, "rb") as fid:
		num_points = read_next_bytes(fid, 8, "Q")[0]
		for point_line_index in range(num_points):
			binary_point_line_properties = read_next_bytes(
				fid, num_bytes=43, format_char_sequence="QdddBBBd")
			point3D_id = binary_point_line_properties[0]
			xyz = np.array(binary_point_line_properties[1:4])
			rgb = np.array(binary_point_line_properties[4:7])
			error = np.array(binary_point_line_properties[7])
			track_length = read_next_bytes(
				fid, num_bytes=8, format_char_sequence="Q")[0]
			track_elems = read_next_bytes(
				fid, num_bytes=8 * track_length,
				format_char_sequence="ii" * track_length)
			image_ids = np.array(tuple(map(int, track_elems[0::2])))
			point2D_idxs = np.array(tuple(map(int, track_elems[1::2])))
			points3D[point3D_id] = Point3D(
				id=point3D_id, xyz=xyz, rgb=rgb,
				error=error, image_ids=image_ids,
				point2D_idxs=point2D_idxs)
	return points3D


def read_model(path, ext):
	if ext == ".txt":
		cameras = read_cameras_text(os.path.join(path, "cameras" + ext))
		images = read_images_text(os.path.join(path, "images" + ext))
		points3D = read_points3D_text(os.path.join(path, "points3D") + ext)
	else:
		cameras = read_cameras_binary(os.path.join(path, "cameras" + ext))
		images = read_images_binary(os.path.join(path, "images" + ext))
		points3D = read_points3d_binary(os.path.join(path, "points3D") + ext)
	return cameras, images, points3D


def qvec2rotmat(qvec):
	return np.array([
		[1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
		 2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
		 2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
		[2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
		 1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
		 2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
		[2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
		 2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
		 1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2]])


def rotmat2qvec(R):
	Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
	K = np.array([
		[Rxx - Ryy - Rzz, 0, 0, 0],
		[Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
		[Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
		[Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
	eigvals, eigvecs = np.linalg.eigh(K)
	qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
	if qvec[0] < 0:
		qvec *= -1
	return qvec


def colmap_sparse(colmap_executable, magick_executable, no_gpu, skip_matching, source_path, camera, resize):
	"""生成sparse"""
	colmap_command = '"{}"'.format(colmap_executable) if len(colmap_executable) > 0 else "colmap"
	magick_command = '"{}"'.format(magick_executable) if len(magick_executable) > 0 else "magick"
	use_gpu = 1 if not no_gpu else 0

	if not skip_matching:
		os.makedirs(source_path + "/distorted/sparse", exist_ok=True)

		## Feature extraction
		feat_extracton_cmd = (
			f"{colmap_command} feature_extractor "
			f"--database_path {source_path}/distorted/database.db "
			f"--image_path {source_path}/img_input "
			f"--ImageReader.single_camera 1 "
			f"--ImageReader.camera_model {camera} "
			f"--FeatureExtraction.use_gpu {str(use_gpu)}"
		)
		exit_code = os.system(feat_extracton_cmd)
		if exit_code != 0:
			logging.error(f"Feature extraction failed with code {exit_code}. Exiting.")
			sys.exit(exit_code)

		## Feature matching
		feat_matching_cmd = colmap_command + " exhaustive_matcher \
            --database_path " + source_path + "/distorted/database.db"
		exit_code = os.system(feat_matching_cmd)
		if exit_code != 0:
			logging.error(f"Feature matching failed with code {exit_code}. Exiting.")
			sys.exit(exit_code)

		### Bundle adjustment
		# The default Mapper tolerance is unnecessarily large,
		# decreasing it speeds up bundle adjustment steps.
		mapper_cmd = (colmap_command + " mapper \
            --database_path " + source_path + "/distorted/database.db \
            --image_path " + source_path + "/img_input \
            --output_path " + source_path + "/distorted/sparse \
            --Mapper.ba_global_function_tolerance=0.000001")
		exit_code = os.system(mapper_cmd)
		if exit_code != 0:
			logging.error(f"Mapper failed with code {exit_code}. Exiting.")
			sys.exit(exit_code)

	### Image undistortion
	## We need to undistort our images into ideal pinhole intrinsics.
	img_undist_cmd = (colmap_command + " image_undistorter \
        --image_path " + source_path + "/img_input \
        --input_path " + source_path + "/distorted/sparse/0 \
        --output_path " + source_path + "\
        --output_type COLMAP")
	exit_code = os.system(img_undist_cmd)
	if exit_code != 0:
		logging.error(f"Mapper failed with code {exit_code}. Exiting.")
		sys.exit(exit_code)

	files = os.listdir(source_path + "/sparse")
	os.makedirs(source_path + "/sparse/0", exist_ok=True)
	# Copy each file from the source directory to the destination directory
	for file in files:
		if file == '0':
			continue
		source_file = os.path.join(source_path, "sparse", file)
		destination_file = os.path.join(source_path, "sparse", "0", file)
		shutil.move(source_file, destination_file)

	if resize:
		print("Copying and resizing...")

		# Resize images.
		os.makedirs(source_path + "/images_2", exist_ok=True)
		os.makedirs(source_path + "/images_4", exist_ok=True)
		os.makedirs(source_path + "/images_8", exist_ok=True)
		# Get the list of files in the source directory
		files = os.listdir(source_path + "/images")
		# Copy each file from the source directory to the destination directory
		for file in files:
			source_file = os.path.join(source_path, "images", file)

			destination_file = os.path.join(source_path, "images_2", file)
			shutil.copy2(source_file, destination_file)
			exit_code = os.system(magick_command + " mogrify -resize 50% " + destination_file)
			if exit_code != 0:
				logging.error(f"50% resize failed with code {exit_code}. Exiting.")
				sys.exit(exit_code)

			destination_file = os.path.join(source_path, "images_4", file)
			shutil.copy2(source_file, destination_file)
			exit_code = os.system(magick_command + " mogrify -resize 25% " + destination_file)
			if exit_code != 0:
				logging.error(f"25% resize failed with code {exit_code}. Exiting.")
				sys.exit(exit_code)

			destination_file = os.path.join(source_path, "images_8", file)
			shutil.copy2(source_file, destination_file)
			exit_code = os.system(magick_command + " mogrify -resize 12.5% " + destination_file)
			if exit_code != 0:
				logging.error(f"12.5% resize failed with code {exit_code}. Exiting.")
				sys.exit(exit_code)


def colmap_views(colmap_executable, base_path, n_views, camera):
	"""生成特定视角数的残数"""
	IS_PYTHON3 = sys.version_info[0] >= 3
	MAX_IMAGE_ID = 2 ** 31 - 1

	CREATE_CAMERAS_TABLE = """CREATE TABLE IF NOT EXISTS cameras
                              (
                                  camera_id
                                  INTEGER
                                  PRIMARY
                                  KEY
                                  AUTOINCREMENT
                                  NOT
                                  NULL,
                                  model
                                  INTEGER
                                  NOT
                                  NULL,
                                  width
                                  INTEGER
                                  NOT
                                  NULL,
                                  height
                                  INTEGER
                                  NOT
                                  NULL,
                                  params
                                  BLOB,
                                  prior_focal_length
                                  INTEGER
                                  NOT
                                  NULL
                              )"""

	CREATE_DESCRIPTORS_TABLE = """CREATE TABLE IF NOT EXISTS descriptors
    (
        image_id
        INTEGER
        PRIMARY
        KEY
        NOT
        NULL,
        rows
        INTEGER
        NOT
        NULL,
        cols
        INTEGER
        NOT
        NULL,
        data
        BLOB,
        FOREIGN
        KEY
                                  (
        image_id
                                  ) REFERENCES images
                                  (
                                      image_id
                                  ) ON DELETE CASCADE)"""

	CREATE_IMAGES_TABLE = """CREATE TABLE IF NOT EXISTS images (
        image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
        name TEXT NOT NULL UNIQUE,
        camera_id INTEGER NOT NULL,
        prior_qw REAL,
        prior_qx REAL,
        prior_qy REAL,
        prior_qz REAL,
        prior_tx REAL,
        prior_ty REAL,
        prior_tz REAL,
        CONSTRAINT image_id_check CHECK(image_id >= 0 and image_id < {}),
        FOREIGN KEY(camera_id) REFERENCES cameras(camera_id))
    """.format(MAX_IMAGE_ID)

	CREATE_TWO_VIEW_GEOMETRIES_TABLE = """
                                       CREATE TABLE IF NOT EXISTS two_view_geometries
                                       (
                                           pair_id
                                           INTEGER
                                           PRIMARY
                                           KEY
                                           NOT
                                           NULL,
                                           rows
                                           INTEGER
                                           NOT
                                           NULL,
                                           cols
                                           INTEGER
                                           NOT
                                           NULL,
                                           data
                                           BLOB,
                                           config
                                           INTEGER
                                           NOT
                                           NULL,
                                           F
                                           BLOB,
                                           E
                                           BLOB,
                                           H
                                           BLOB,
                                           qvec
                                           BLOB,
                                           tvec
                                           BLOB
                                       ) \
	                                   """

	CREATE_KEYPOINTS_TABLE = """CREATE TABLE IF NOT EXISTS keypoints
    (
        image_id
        INTEGER
        PRIMARY
        KEY
        NOT
        NULL,
        rows
        INTEGER
        NOT
        NULL,
        cols
        INTEGER
        NOT
        NULL,
        data
        BLOB,
        FOREIGN
        KEY
                                (
        image_id
                                ) REFERENCES images
                                (
                                    image_id
                                ) ON DELETE CASCADE) \
	                         """

	CREATE_MATCHES_TABLE = """CREATE TABLE IF NOT EXISTS matches
                              (
                                  pair_id
                                  INTEGER
                                  PRIMARY
                                  KEY
                                  NOT
                                  NULL,
                                  rows
                                  INTEGER
                                  NOT
                                  NULL,
                                  cols
                                  INTEGER
                                  NOT
                                  NULL,
                                  data
                                  BLOB
                              )"""

	CREATE_NAME_INDEX = \
		"CREATE UNIQUE INDEX IF NOT EXISTS index_name ON images(name)"

	CREATE_ALL = "; ".join([
		CREATE_CAMERAS_TABLE,
		CREATE_IMAGES_TABLE,
		CREATE_KEYPOINTS_TABLE,
		CREATE_DESCRIPTORS_TABLE,
		CREATE_MATCHES_TABLE,
		CREATE_TWO_VIEW_GEOMETRIES_TABLE,
		CREATE_NAME_INDEX
	])

	llffhold = 8
	view_path = f"{n_views}_views"
	# 统一使用Windows路径分隔符
	base_scene_path = base_path
	view_full_path = os.path.join(base_scene_path, view_path)
	images_src_path = os.path.join(base_scene_path, "images")
	sparse_src_path = os.path.join(base_scene_path, "sparse", "0")

	# 切换工作目录并创建文件夹
	os.chdir(base_scene_path)
	# Windows删除目录用rmdir /s /q
	if os.path.exists(view_path):
		shutil.rmtree(view_path)
	os.mkdir(view_path)
	os.chdir(view_full_path)
	os.makedirs("created", exist_ok=True)
	os.makedirs("triangulated", exist_ok=True)
	os.makedirs("images", exist_ok=True)

	colmap_command = '"{}"'.format(colmap_executable) if len(colmap_executable) > 0 else "colmap"

	# COLMAP命令使用绝对路径或确保已加入系统环境变量
	os.system(f"{colmap_command} model_converter --input_path {sparse_src_path} --output_path {sparse_src_path} --output_type TXT")

	images = {}
	images_txt_path = os.path.join(sparse_src_path, "images.txt")
	with open(images_txt_path, "r") as fid:
		while True:
			line = fid.readline()
			if not line:
				break
			line = line.strip()
			if len(line) > 0 and line[0] != "#":
				elems = line.split()
				qvec = np.array(tuple(map(float, elems[1:5])))
				tvec = np.array(tuple(map(float, elems[5:8])))
				camera_id = int(elems[8])
				image_name = elems[9]
				fid.readline().split()
				images[image_name] = elems[1:]

	img_list = sorted(images.keys(), key=lambda x: x)

	train_img_list = [c for idx, c in enumerate(img_list) if idx % llffhold != 0]

	if n_views > 0:
		idx_sub = [round_python3(i) for i in np.linspace(0, len(train_img_list) - 1, n_views)]
		train_img_list = [c for idx, c in enumerate(train_img_list) if idx in idx_sub]

	# 复制图片
	for img_name in train_img_list:
		src_img = os.path.join(images_src_path, img_name)
		dst_img = os.path.join("images", img_name)
		os.system(f"copy \"{src_img}\" \"{dst_img}\"")

	# 复制相机文件
	cameras_src = os.path.join(sparse_src_path, "cameras.txt")
	cameras_dst = os.path.join("created", "cameras.txt")
	os.system(f"copy \"{cameras_src}\" \"{cameras_dst}\"")

	# 创建空的points3D.txt
	with open(os.path.join("created", "points3D.txt"), "w") as fid:
		pass

	# COLMAP特征提取与匹配
	db_path = f"database.db"
	# res = os.popen(f'colmap feature_extractor --database_path {db_path} --image_path images --SiftExtraction.max_image_size 4032 --SiftExtraction.max_num_features 32768 --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1').read()
	res = os.popen(f'{colmap_command} feature_extractor --database_path {db_path} --image_path images '
	               f'--ImageReader.camera_model {camera} --ImageReader.single_camera 1 '
	               f'--SiftExtraction.max_image_size 4032 --SiftExtraction.max_num_features 32768 '
	               f'--SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1').read()
	os.system(f'{colmap_command} exhaustive_matcher --database_path {db_path}')

	# 处理数据库与images.txt
	db = COLMAPDatabase.connect(db_path)
	db_images = db.execute("SELECT * FROM images")
	img_rank = [db_image[1] for db_image in db_images]
	# print(img_rank, res)

	with open(os.path.join("created", "images.txt"), "w") as fid:
		for idx, img_name in enumerate(img_rank):
			base_name = os.path.basename(img_name)
			data = [str(1 + idx)] + [' ' + item for item in images[base_name]] + ['\n\n']
			fid.writelines(data)

	# COLMAP后续处理
	created_path = "created"
	triangulated_path = "triangulated"
	os.system(f'{colmap_command} point_triangulator --database_path {db_path} --image_path images --input_path {created_path} --output_path {triangulated_path} --Mapper.ba_local_max_num_iterations 40 --Mapper.ba_local_max_refinements 3 --Mapper.ba_global_max_num_iterations 100')
	os.system(f'{colmap_command} model_converter --input_path {triangulated_path} --output_path {triangulated_path} --output_type TXT')
	os.system(f'{colmap_command} image_undistorter --image_path images --input_path {triangulated_path} --output_path dense')
	os.system(f'{colmap_command} patch_match_stereo --workspace_path dense')
	os.system(f'{colmap_command} stereo_fusion --workspace_path dense --output_path dense/fused.ply')


# os.chdir('..')

def colmap_img2pose(match_type, basedir, factors):
	files_needed = ['{}.bin'.format(f) for f in ['cameras', 'images', 'points3D']]
	if os.path.exists(os.path.join(basedir, 'sparse/0')):
		files_had = os.listdir(os.path.join(basedir, 'sparse/0'))
	else:
		files_had = []
	# print(files_needed)
	# print(files_had)
	if not all([f in files_had for f in files_needed]):
		print('Need to run COLMAP')
		run_colmap(basedir, match_type)
	else:
		print('Don\'t need to run COLMAP')

	print('Post-colmap')

	poses, pts3d, perm = load_colmap_data(basedir)

	save_poses(basedir, poses, pts3d, perm)

	if factors is not None:
		print('Factors:', factors)
		minify(basedir, factors)

	print('Done with imgs2poses')

	return True


def remove_dir(source_path, n_views):
	os.remove(f'{source_path}/run-colmap-geometric.sh')
	os.remove(f'{source_path}/run-colmap-photometric.sh')

	shutil.rmtree(f'{source_path}/distorted')
	shutil.rmtree(f'{source_path}/stereo')

	shutil.move(f'{source_path}/{n_views}_views/dense/fused.ply', f'{source_path}')
	shutil.rmtree(f'{source_path}/{n_views}_views')

	os.makedirs(f'{source_path}/{n_views}_views/dense', exist_ok=True)
	shutil.move(f'{source_path}/fused.ply', f'{source_path}/{n_views}_views/dense/fused.ply')
