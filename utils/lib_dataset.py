import glob
import os
import shutil
import subprocess

import numpy as np
import cv2
import torch
from tqdm import tqdm
from rembg import remove
from rembg.session_factory import new_session
from PIL import Image


def _magicman_preprocess_image(img_pil, ratio=1.85 / 2.0, resolution=512, bg='white'):
	img = np.array(img_pil)  # H,W,C=3

	# remove background
	img_rembg = remove(img, post_process_mask=True, session=new_session("u2net"))

	# resize & center human
	ret, mask = cv2.threshold(img_rembg[..., -1], 0, 255, cv2.THRESH_BINARY)
	x, y, w, h = cv2.boundingRect(mask)
	max_size = max(w, h)
	side_len = int(max_size / ratio)
	padded_image = np.zeros((side_len, side_len, 4), dtype=np.uint8)
	center = side_len // 2
	padded_image[
		center - h // 2: center - h // 2 + h,
		center - w // 2: center - w // 2 + w,
	] = img_rembg[y: y + h, x: x + w]

	# resize image
	rgba = Image.fromarray(padded_image).resize((resolution, resolution), Image.LANCZOS)

	rgb_pil = None
	if bg == 'white':
		# white bg
		rgba_arr = np.array(rgba) / 255.0
		rgb = rgba_arr[..., :3] * rgba_arr[..., -1:] + (1 - rgba_arr[..., -1:])
		rgb_pil = Image.fromarray((rgb * 255).astype(np.uint8))
	elif bg == 'black':
		# black bg
		rgba_arr = np.array(rgba) / 255.0
		rgb = rgba_arr[..., :3] * rgba_arr[..., -1:] + 0  # 背景改为黑色
		rgb_pil = Image.fromarray((rgb * 255).astype(np.uint8))

	return rgb_pil


def magicman_crop(data_root, layer1, layer2, bg='white', replace=True):
	for l1 in layer1:
		for l2 in layer2:
			img_path = sorted(glob.glob(f'{data_root}/{l1}/{l2}/images/*.png') + glob.glob(f'{data_root}/{l1}/{l2}/images/*.jpg'))
			output_path = f'{data_root}/{l1}/{l2}/temp-images/'
			if not os.path.exists(output_path):
				os.makedirs(output_path)

			for img in img_path:
				img_path = Image.open(img)
				rgb = _magicman_preprocess_image(img_path, bg=bg)

				rgb.save(output_path + img.split('/')[-1].split('\\')[-1])

	if replace:
		for l1 in layer1:
			for l2 in layer2:
				replace_path = f'{data_root}/{l1}/{l2}/temp-images'
				if os.path.exists(replace_path.replace('temp-images', 'images')):
					shutil.rmtree(replace_path.replace('temp-images', 'images'), ignore_errors=True)
				# rename
				os.rename(replace_path, replace_path.replace('temp-images', 'images'))


def _openpose_run(image_path, output_path, openpose_path='D:\\Program_Work\\Environment-Openpose\\bin\\OpenPoseDemo.exe'):
	subprocess.run(['cmd.exe', '/c', openpose_path, '--image_dir', image_path, '--write_json', output_path])


def openpose_generate(data_root, layer1, layer2):
	for l1 in layer1:
		for l2 in layer2:
			image_path = f'{data_root}\\{l1}\\{l2}\\images'
			output_path = f'{data_root}\\{l1}\\{l2}\\keypoints_json'

			if not os.path.exists(output_path):
				os.makedirs(output_path)

			_openpose_run(image_path=image_path, output_path=output_path)


def change_background_color(data_root, layer1, layer2, color_type='black', replace=True):
	if color_type == 'black':
		color = [0, 0, 0]
	elif color_type == 'white':
		color = [255, 255, 255]
	elif color_type == 'green':
		color = [50, 205, 50]
	else:
		color = [0, 0, 0]

	for l1 in layer1:
		for l2 in layer2:
			image_path = sorted(glob.glob(f'{data_root}/{l1}/{l2}/images/*.png'))
			mask_path = sorted(glob.glob(f'{data_root}/{l1}/{l2}/masks/*.png'))
			output_path = f'{data_root}/{l1}/{l2}/images_{color_type}'
			if not os.path.exists(output_path):
				os.makedirs(output_path)

			for img_path, msk_path in zip(image_path, mask_path):
				filename = img_path.split('/')[-1].split('\\')[-1]

				image = cv2.imread(img_path).copy()
				mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
				image[mask == 0] = color  # [0, 0, 0] black | [255, 255, 255] white

				cv2.imwrite(f'{output_path}/{filename}', image)

	if replace:
		for l1 in layer1:
			for l2 in layer2:  # player
				replace_path = f'{data_root}/{l1}/{l2}/images_{color_type}'
				if os.path.exists(replace_path.replace(f'images_{color_type}', 'images')):
					shutil.rmtree(replace_path.replace(f'images_{color_type}', 'images'), ignore_errors=True)

				os.rename(replace_path, replace_path.replace(f'images_{color_type}', 'images'))


def upsample_huggingface(data_root, layer1, layer2, model_id, replace=False):
	device = "cuda" if torch.cuda.is_available() else "cpu"
	# device = 'cpu'
	pipeline = LDMSuperResolutionPipeline.from_pretrained(model_id)
	pipeline = pipeline.to(device)

	for l1 in layer1:
		for l2 in layer2:
			image_path = sorted(glob.glob(f'{data_root}/{l1}/{l2}/images/*.png'))
			output_path = f'{data_root}/{l1}/{l2}/temp-upsample'
			if not os.path.exists(output_path):
				os.makedirs(output_path)

			for img_path in image_path:
				img = Image.open(img_path).convert('RGB')
				filename = img_path.split('/')[-1].split('\\')[-1]

				upscaled_image = pipeline(img, num_inference_steps=50, eta=1).image[0]
				upscaled_image.save(f'{output_path}/{filename}')

	if replace:
		for l1 in layer1:
			for l2 in layer2:
				replace_path = f'{data_root}/{l1}/{l2}/temp-upsample'
				if os.path.exists(replace_path.replace('temp-upsample', 'images')):
					shutil.rmtree(replace_path.replace('temp-upsample', 'images'), ignore_errors=True)

				os.rename(replace_path, replace_path.replace('temp-upsample', 'images'))


def _pad_image_to_square(image_path, target_size, downsample=None):
	# 读取图像
	img = cv2.imread(image_path)

	# 获取图像的宽度和高度
	height, width, _ = img.shape

	# 如果图像的最大边小于目标尺寸，则将图像缩放到目标尺寸
	if max(width, height) < target_size:
		ratio = target_size / max(width, height)
		width = int(width * ratio)
		height = int(height * ratio)
		img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

	# 计算需要填充的像素
	delta_w = target_size - width
	delta_h = target_size - height
	top, bottom = delta_h // 2, delta_h - (delta_h // 2)
	left, right = delta_w // 2, delta_w - (delta_w // 2)

	# 使用白色填充图像
	padded_img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[255, 255, 255])

	if downsample is not None and isinstance(downsample, int):
		padded_img = cv2.resize(padded_img, (downsample, downsample), cv2.INTER_AREA)

	return padded_img


def pad_image(data_root, layer1, layer2, target_size=1024, downsample=512, replace=False):
	for l1 in layer1:
		for l2 in layer2:
			img_list = sorted(glob.glob(f'{data_root}/{l1}/{l2}/images/*.png') + glob.glob(f'{data_root}/{l1}/{l2}/images/*.jpg'))
			output_path = f'{data_root}/{l1}/{l2}/temp-images/'

			if not os.path.exists(output_path):
				os.makedirs(output_path)

			for img_path in img_list:
				img_name = img_path.split('/')[-1].split('\\')[-1]
				rgb = _pad_image_to_square(image_path=img_path, target_size=target_size, downsample=downsample)

				cv2.imwrite(f'{output_path}/{img_name}', rgb)

	if replace:
		for l1 in layer1:
			for l2 in layer2:
				replace_path = f'{data_root}/{l1}/{l2}/temp-images'
				if os.path.exists(replace_path.replace('temp-images', 'images')):
					shutil.rmtree(replace_path.replace('temp-images', 'images'), ignore_errors=True)
				# rename
				os.rename(replace_path, replace_path.replace('temp-images', 'images'))


def camera_intri_extri(data_root, layer1, layer2, chessboard_shape, chessboard_per_size, save_conners=False, save_intri=False, save_extri=False):
	w, h = chessboard_shape  # 棋盘的角点长宽
	cp_int = np.zeros((w * h, 3), np.float32)
	cp_int[:, :2] = np.mgrid[0:w, 0:h].T.reshape(-1, 2)
	cp_world = cp_int * chessboard_per_size

	result = {}
	for l1 in layer1:
		for l2 in layer2:
			obj_points, img_points = [], []
			images_list = sorted(glob.glob(f'{data_root}/{l1}/{l2}/images/*.png')) + glob.glob(f'{data_root}/{l1}/{l2}/images/*.jpg')
			img_wh = cv2.imread(images_list[0]).shape[1::-1]  # (h, w, c) -> (w, h)
			for img_path in tqdm(images_list, desc=f'{l1}/{l2}'):
				assert cv2.imread(img_path).shape[1::-1] == img_wh, f'{cv2.imread(img_path).shape[1::-1]} != {img_wh}'

				img = cv2.imread(img_path)
				gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
				ret, cp_img = cv2.findChessboardCorners(gray_img, (w, h), None)

				if ret:
					obj_points.append(cp_world)
					img_points.append(cp_img)

					if save_conners:
						save_path = f'{data_root}/{l1}/{l2}/conners'
						os.makedirs(save_path, exist_ok=True)
						cv2.drawChessboardCorners(img, (w, h), cp_img, ret)
						cv2.imwrite(f'{save_path}/{img_path.split(os.sep)[-1]}', img)
				else:
					print('could not find corners')
			# camera calibrate
			result[f'{l1}/{l2}'] = cv2.calibrateCamera(obj_points, img_points, img_wh, None, None)

			save_yaml_path = f'{data_root}/{l1}/{l2}'
			ret, mtx, dist, rvecs, tvecs = result[f'{l1}/{l2}']

			if save_intri and len(images_list) > 1:
				# 仅多张照片允许保存为内参yaml
				print('saving intrinsics')
				fs = cv2.FileStorage(f'{save_yaml_path}/intri.yaml', cv2.FILE_STORAGE_WRITE)
				fs.write('K', mtx)
				fs.write('D', dist)
				fs.release()
			if save_extri and len(images_list) == 1:
				# 仅单张照片允许保存为外参yaml
				print('saving extrinsic')
				fs = cv2.FileStorage(f'{save_yaml_path}/extri.yaml', cv2.FILE_STORAGE_WRITE)
				fs.write('Rot', rvecs[0])
				fs.write('T', tvecs[0])
				fs.release()

	return result
